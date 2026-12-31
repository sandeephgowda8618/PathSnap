"""Labelled training data: cached per trip, with trip-grouped folds."""

from __future__ import annotations

import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .candidates import Candidates, find_candidates
from .config import Config
from .decoder import Lattice, build_lattice
from .features import FEATURES, build_features
from .io import list_trips, load_route, load_trip
from .labels import align_route
from .network import Trip, prepare_trip


@dataclass
class Labelled:
    trip_id: str
    trip: Trip
    cands: Candidates
    x: pd.DataFrame
    lattice: Lattice
    route: np.ndarray
    ref: np.ndarray  # reference road per point, original arc id
    ref_dist: np.ndarray
    y: np.ndarray  # 1 where the candidate is the reference road

    @property
    def found(self) -> np.ndarray:
        """Points whose reference road is among the candidates."""
        return np.bincount(self.cands.point, self.y, minlength=len(self.ref)) > 0


def label_trip(folder: Path, cfg: Config) -> Labelled:
    raw = load_trip(folder)
    trip = prepare_trip(raw, cfg.prepare)
    c = find_candidates(trip, cfg.prepare)
    x = build_features(trip, c)  # built before the route is read
    route = load_route(folder, len(raw.arcs))
    ref, ref_dist, _ = align_route(trip, route, cfg.label)
    y = (trip.net.arc_id[c.arc] == ref[c.point]).astype(np.int8)
    trip.to_xy = None  # not picklable, and not needed for training
    return Labelled(folder.name, trip, c, x, build_lattice(trip, c), route, ref, ref_dist, y)


def _cached(folder: Path, cfg: Config, key: str) -> Labelled:
    out = cfg.path("cache") / key / f"{folder.name}.pkl"
    if out.exists():
        return pickle.loads(out.read_bytes())
    item = label_trip(folder, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(item))
    return item


def load_partition(root: Path, cfg: Config, jobs: int = 6) -> list[Labelled]:
    """Label every trip in a folder. The cache key covers the settings, the features and the source code."""
    src = b"".join(
        (Path(__file__).parent / f"{m}.py").read_bytes()
        for m in ("geo", "network", "labels", "candidates", "features", "decoder", "dataset")
    )
    settings = json.dumps([cfg.prepare.model_dump(), cfg.label.model_dump(), FEATURES]).encode()
    key = hashlib.sha256(src + settings).hexdigest()[:12]
    folders = list_trips(root)
    if not folders:
        raise FileNotFoundError(f"no trips found in {root}")
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(_cached, folders, [cfg] * len(folders), [key] * len(folders)))


def make_folds(items: list[Labelled], k: int, seed: int) -> dict[str, int]:
    """Assign whole trips to folds, balancing the number of points."""
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(len(items)), key=lambda i: -min(len(items[i].ref), 3000))
    load, fold = np.zeros(k), {}
    for i in order:
        f = int(np.argmin(load))
        fold[items[i].trip_id] = f
        load[f] += min(len(items[i].ref), 3000)
    return fold


@dataclass
class Sample:
    x: np.ndarray
    y: np.ndarray
    ptr: np.ndarray


def sample_points(items: list[Labelled], cap: int, max_ref_dist: float, seed: int) -> Sample:
    """Whole candidate groups from trusted points, at most `cap` points per trip so long trips cannot dominate."""
    xs, ys, sizes = [], [], []
    for it in items:
        ok = np.flatnonzero(it.found & (it.ref_dist <= max_ref_dist))
        if len(ok) > cap:
            rng = np.random.default_rng([seed, int(it.trip_id)])
            ok = np.sort(rng.choice(ok, cap, replace=False))
        if len(ok) == 0:
            continue
        rows = np.isin(it.cands.point, ok)
        xs.append(it.x.to_numpy()[rows])
        ys.append(it.y[rows])
        sizes.append(np.diff(it.cands.ptr)[ok])
    return Sample(np.concatenate(xs), np.concatenate(ys), np.r_[0, np.cumsum(np.concatenate(sizes))])
