"""Data-quality report for the raw trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .config import Config
from .io import list_trips, load_route, load_trip
from .labels import align_route
from .network import prepare_trip


def audit_trip(folder: Path, cfg: Config) -> dict:
    raw = load_trip(folder)
    trip = prepare_trip(raw, cfg.prepare)
    route = load_route(folder, len(raw.arcs))
    _, d, pos = align_route(trip, route, cfg.label)
    dt = np.diff(trip.t)
    n = len(raw.nodes)
    g = coo_matrix((np.ones(len(raw.arcs)), raw.arcs.T), shape=(n, n))
    return {
        "trip": folder.name,
        "points": len(raw.t),
        "dropped_points": trip.dropped,
        "missing_values": int(np.isnan(raw.lonlat).any(1).sum()),
        "km": round(float(np.hypot(*np.diff(trip.xy, axis=0).T).sum()) / 1000, 2),
        "irregular_steps_pct": round(float((dt != 1).mean()) * 100, 2),
        "longest_gap_s": float(dt.max()),
        "segments": int(trip.seg[-1]) + 1,
        "roads": len(raw.arcs),
        "isolated_nodes": int(n - len(np.unique(raw.arcs))),
        "road_components": int(connected_components(g, directed=False)[0]),
        "route_roads": len(route),
        "route_repeats": int(len(route) - len(np.unique(route))),
        "route_breaks": int((raw.arcs[route[:-1], 1] != raw.arcs[route[1:], 0]).sum()),
        "ref_dist_median_m": round(float(np.median(d)), 2),
        "ref_dist_p95_m": round(float(np.percentile(d, 95)), 2),
        "untrusted_points_pct": round(float((d > cfg.label.max_ref_dist_m).mean()) * 100, 2),
        "label_backsteps": int((np.diff(pos) < 0).sum()),
    }


def audit(cfg: Config) -> pd.DataFrame:
    rows = []
    for part in ("train", "test"):
        rows += [{"partition": part, **audit_trip(f, cfg)} for f in list_trips(cfg.path(part))]
    df = pd.DataFrame(rows)
    out = cfg.path("reports")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data_audit.csv", index=False)
    print(df.groupby("partition")[["points", "km", "roads", "missing_values", "dropped_points"]].sum().to_string())
    bad = df[df.untrusted_points_pct > 5]
    print("\nTrips with more than 5% of points over the trusted distance from their reference:")
    print(bad[["partition", "trip", "ref_dist_median_m", "untrusted_points_pct"]].to_string(index=False))
    return df
