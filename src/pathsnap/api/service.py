"""What the API does, separate from HTTP."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from ..config import Config
from ..io import RawTrip, list_trips, load_route, load_trip
from ..model import Bundle
from ..pipeline import Match, match_trip, rows_to_arcs

ROADS_MARGIN_M = 1500.0
MAX_ROADS = 40_000


def _lonlat(m: Match, xy: np.ndarray) -> list[list[float]]:
    lon, lat = m.trip.to_xy.transform(xy[:, 0], xy[:, 1], direction="INVERSE")
    return np.round(np.column_stack([lon, lat]), 6).tolist()


def _on_road(m: Match, row: np.ndarray) -> np.ndarray:
    """Position on the given candidate road for each point; the GPS position where there is none."""
    out, net = m.trip.xy.copy(), m.trip.net
    ok = row >= 0
    if ok.any():
        arc, f = m.cands.arc[row[ok]], m.cands.frac[row[ok]][:, None]
        out[ok] = net.a[arc] * (1 - f) + net.b[arc] * f
    return out


def _nearby_roads(m: Match) -> list[list[list[float]]]:
    """Road geometry around the trip for drawing, each street once."""
    net, xy = m.trip.net, m.trip.xy
    lo, hi = xy.min(0) - ROADS_MARGIN_M, xy.max(0) + ROADS_MARGIN_M
    keep = (np.maximum(net.a, net.b) >= lo).all(1) & (np.minimum(net.a, net.b) <= hi).all(1)
    keep &= (net.twin < 0) | (np.arange(len(net.u)) < net.twin)
    idx = np.flatnonzero(keep)
    if len(idx) > MAX_ROADS:  # very large areas: keep the longest streets
        idx = idx[np.argsort(-net.length[idx])[:MAX_ROADS]]
    ends = _lonlat(m, np.concatenate([net.a[idx], net.b[idx]])) if len(idx) else []
    return [[ends[i], ends[i + len(idx)]] for i in range(len(idx))]


def _candidates_view(m: Match, limit: int = 5000) -> list[dict]:
    """Candidate roads and probabilities for up to `limit` evenly spaced points, for the inspector."""
    c, net = m.cands, m.trip.net
    out = []
    for i in np.unique(np.linspace(0, len(m.arc) - 1, min(limit, len(m.arc))).astype(int)):
        rows = np.arange(c.ptr[i], c.ptr[i + 1])
        rows = rows[np.argsort(-m.proba[rows])][:4]
        if len(rows) == 0:
            continue
        ends = _lonlat(m, np.concatenate([net.a[c.arc[rows]], net.b[c.arc[rows]]]))
        out.append(
            {
                "point": int(i),
                "roads": [
                    {
                        "id": int(net.arc_id[c.arc[r]]),
                        "p": round(float(m.proba[r]), 4),
                        "distance_m": round(float(c.dist[r]), 1),
                        "line": [ends[k], ends[k + len(rows)]],
                    }
                    for k, r in enumerate(rows)
                ],
            }
        )
    return out


def to_payload(m: Match) -> dict:
    t, net = m.trip, m.trip.net
    nearest = rows_to_arcs(m.nearest_row, m.cands, t)
    ends = [np.concatenate([net.a[p[:1]], net.b[p]]) for p in m.route]
    matched = m.arc >= 0
    conf = m.decoded.confidence
    return {
        "trip_id": t.trip_id,
        "summary": {
            "points": len(t.xy),
            "dropped_points": t.dropped,
            "unmatched_points": int((~matched).sum()),
            "duration_s": float(t.t[-1] - t.t[0]),
            "segments": int(t.seg[-1]) + 1,
            "route_pieces": len(m.route),
            "route_km": round(float(sum(net.length[p].sum() for p in m.route)) / 1000, 3),
            "mean_confidence": round(float(conf[matched].mean()), 4) if matched.any() else None,
            "corrected_points": int((m.arc != nearest).sum()),
            "roads_searched": t.n_raw_arcs,
        },
        "points": {
            "obs": t.obs_idx.tolist(),
            "t": np.round(t.t - t.t[0], 2).tolist(),
            "gps": np.round(t.lonlat, 6).tolist(),
            "snapped": _lonlat(m, _on_road(m, m.decoded.row)),
            "nearest": _lonlat(m, _on_road(m, m.nearest_row)),
            "road": m.arc.tolist(),
            "nearest_road": nearest.tolist(),
            "confidence": [None if np.isnan(x) else round(float(x), 4) for x in conf],
        },
        "route": [_lonlat(m, e) for e in ends],
        "roads": _nearby_roads(m),
        "candidates": _candidates_view(m),
        "timing_ms": m.timing_ms,
    }


class Service:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.bundle = Bundle.load(cfg.path("models"))
        self.folders: dict[str, Path] = {p.name: p for p in list_trips(cfg.path("test"))}
        if self.folders:  # compile the kernels before the first visitor arrives
            match_trip(load_trip(next(iter(self.folders.values()))), self.bundle)

    @cached_property
    def trips(self) -> list[dict]:
        out = []
        for trip_id, folder in self.folders.items():
            raw = load_trip(folder)
            out.append(
                {
                    "id": trip_id,
                    "points": len(raw.t),
                    "duration_s": float(raw.t[-1] - raw.t[0]),
                    "roads": len(raw.arcs),
                    "center": np.round(np.nanmedian(raw.lonlat, 0), 4).tolist(),
                }
            )
        return out

    @cached_property
    def reports(self) -> dict:
        folder = self.cfg.path("reports")
        return {
            name: json.loads((folder / f"{name}.json").read_text()) if (folder / f"{name}.json").exists() else None
            for name in ("evaluation", "training")
        }

    def match_known(self, trip_id: str) -> dict:
        folder = self.folders[trip_id]
        m = match_trip(load_trip(folder), self.bundle)
        # The prediction is finished before the reference is read, and only the scores leave the server.
        return {**to_payload(m), "evaluation": self._score(folder, m)}

    def _score(self, folder: Path, m: Match) -> dict | None:
        from ..evaluation import score_match
        from ..labels import align_route

        if not (folder / f"{folder.name}.route").exists():
            return None
        route = load_route(folder, m.trip.n_raw_arcs)
        ref, _, _ = align_route(m.trip, route, self.cfg.label)
        return score_match(m, ref, route)

    def match_raw(self, raw: RawTrip) -> dict:
        return {**to_payload(match_trip(raw, self.bundle)), "evaluation": None}
