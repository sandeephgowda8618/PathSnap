"""Inference: raw trip in, matched trip out. This module never touches a reference route."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .candidates import Candidates, find_candidates
from .decoder import Decoded, build_lattice, decode, fill_route
from .features import build_features
from .io import RawTrip
from .model import Bundle
from .network import Trip, prepare_trip


@dataclass
class Match:
    trip: Trip
    cands: Candidates
    proba: np.ndarray
    decoded: Decoded
    nearest_row: np.ndarray  # per point, row of the nearest road (heading picks the direction): the no-model baseline
    arc_model: np.ndarray  # per point, original arc id from the classifier alone (-1 if none)
    arc: np.ndarray  # per point, original arc id after decoding (-1 if none)
    route: list[np.ndarray]  # unbroken pieces of local arcs
    timing_ms: dict[str, float]


def argmax_rows(proba: np.ndarray, ptr: np.ndarray) -> np.ndarray:
    """Most probable candidate row per point, -1 for points without candidates."""
    out = np.full(len(ptr) - 1, -1, dtype=np.int64)
    point = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    order = np.lexsort((-np.arange(len(proba)), proba))  # ties go to the nearer road
    out[point[order]] = order
    return out


def nearest_rows(c: Candidates, cos: np.ndarray) -> np.ndarray:
    """Nearest candidate per point. Both directions of a street are equally near, so heading breaks the tie."""
    out = np.full(len(c.ptr) - 1, -1, dtype=np.int64)
    order = np.lexsort((np.nan_to_num(cos), -np.round(c.dist, 3)))
    out[c.point[order]] = order
    return out


def rows_to_arcs(rows: np.ndarray, c: Candidates, trip: Trip) -> np.ndarray:
    out = np.full(len(rows), -1, dtype=np.int64)
    ok = rows >= 0
    out[ok] = trip.net.arc_id[c.arc[rows[ok]]]
    return out


def match_trip(raw: RawTrip, bundle: Bundle) -> Match:
    marks = [time.perf_counter()]

    def lap():
        marks.append(time.perf_counter())
        return round((marks[-1] - marks[-2]) * 1000, 2)

    timing = {}
    trip = prepare_trip(raw, bundle.prepare)
    timing["prepare"] = lap()
    cands = find_candidates(trip, bundle.prepare)
    timing["candidates"] = lap()
    x = build_features(trip, cands)
    timing["features"] = lap()
    proba = bundle.predict(x, cands.ptr)
    timing["model"] = lap()
    dec = decode(len(trip.xy), cands, build_lattice(trip, cands), proba, bundle.decoder)
    local = np.where(dec.row >= 0, cands.arc[np.maximum(dec.row, 0)], -1) if len(cands.arc) else dec.row
    route = fill_route(trip.net, local, dec.chain, trip.xy)
    timing["decoder"] = lap()
    timing["total"] = round((marks[-1] - marks[0]) * 1000, 2)
    return Match(
        trip=trip,
        cands=cands,
        proba=proba,
        decoded=dec,
        nearest_row=nearest_rows(cands, x["cos_3"].to_numpy()),
        arc_model=rows_to_arcs(argmax_rows(proba, cands.ptr), cands, trip),
        arc=rows_to_arcs(dec.row, cands, trip),
        route=route,
        timing_ms=timing,
    )
