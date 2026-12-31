"""Turn a raw trip into cleaned, projected points plus a cropped directed road graph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import Transformer

from .config import PrepareCfg
from .io import RawTrip, TripFormatError


@dataclass
class Network:
    """Cropped directed graph in local metres. Arcs are straight segments u -> v."""

    arc_id: np.ndarray  # original arc id of each local arc
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray  # (E, 2) start xy
    b: np.ndarray  # (E, 2) end xy
    length: np.ndarray
    twin: np.ndarray  # local index of the opposite-direction arc, -1 if one-way
    out_ptr: np.ndarray  # CSR: arcs leaving each node
    out_arc: np.ndarray
    in_ptr: np.ndarray  # CSR: arcs entering each node
    in_arc: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.out_ptr) - 1


@dataclass
class Trip:
    trip_id: str
    obs_idx: np.ndarray  # row in the original .track file
    lonlat: np.ndarray
    xy: np.ndarray
    t: np.ndarray
    seg: np.ndarray  # segment number, non-decreasing
    net: Network
    dropped: int
    n_raw_arcs: int
    to_xy: Transformer


def local_projection(lonlat: np.ndarray) -> Transformer:
    """Transverse Mercator centred on the trip: distances near the trip are true metres anywhere on Earth."""
    lon, lat = np.median(lonlat, axis=0)
    crs = f"+proj=tmerc +lat_0={lat:.6f} +lon_0={lon:.6f} +k=1 +ellps=WGS84 +units=m"
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def _csr(node: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(node, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, node + 1, 1)
    return np.cumsum(ptr), order.astype(np.int64)


def build_network(xy_nodes: np.ndarray, arcs: np.ndarray, arc_id: np.ndarray) -> Network:
    used, inv = np.unique(arcs, return_inverse=True)
    inv = inv.reshape(-1, 2)
    u, v = inv[:, 0].astype(np.int64), inv[:, 1].astype(np.int64)
    n = len(used)
    a, b = xy_nodes[used[u]], xy_nodes[used[v]]
    length = np.maximum(np.hypot(*(b - a).T), 0.01)
    key, rev = u * n + v, v * n + u
    order = np.argsort(key)
    pos = np.clip(np.searchsorted(key[order], rev), 0, max(len(key) - 1, 0))
    twin = np.where(key[order][pos] == rev, order[pos], -1).astype(np.int64)
    out_ptr, out_arc = _csr(u, n)
    in_ptr, in_arc = _csr(v, n)
    return Network(arc_id, u, v, a, b, length, twin, out_ptr, out_arc, in_ptr, in_arc)


def clean_points(raw: RawTrip) -> np.ndarray:
    """Indices of usable points in time order; invalid coordinates and repeated timestamps are dropped."""
    ok = np.isfinite(raw.lonlat).all(1) & np.isfinite(raw.t)
    ok &= (np.abs(raw.lonlat[:, 0]) <= 180) & (np.abs(raw.lonlat[:, 1]) <= 90)
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(raw.t[idx], kind="stable")]
    keep = np.r_[True, np.diff(raw.t[idx]) > 0] if len(idx) else np.zeros(0, bool)
    return idx[keep]


def prepare_trip(raw: RawTrip, cfg: PrepareCfg) -> Trip:
    idx = clean_points(raw)
    if len(idx) < 2:
        raise TripFormatError(".track needs at least two valid points")
    lonlat, t = raw.lonlat[idx], raw.t[idx]
    tf = local_projection(lonlat)
    xy = np.column_stack(tf.transform(lonlat[:, 0], lonlat[:, 1]))
    nodes = np.column_stack(tf.transform(raw.nodes[:, 0], raw.nodes[:, 1]))
    if not np.isfinite(nodes).all():
        nodes = np.where(np.isfinite(nodes), nodes, 1e9)

    dt = np.diff(t)
    speed = np.hypot(*np.diff(xy, axis=0).T) / dt
    seg = np.r_[0, np.cumsum((dt > cfg.gap_s) | (speed > cfg.max_speed_ms))].astype(np.int64)

    # Crop with arc bounding boxes so long arcs that only pass through are kept.
    lo, hi = xy.min(0) - cfg.crop_margin_m, xy.max(0) + cfg.crop_margin_m
    a, b = nodes[raw.arcs[:, 0]], nodes[raw.arcs[:, 1]]
    keep = np.flatnonzero((np.maximum(a, b) >= lo).all(1) & (np.minimum(a, b) <= hi).all(1))
    if len(keep) == 0:
        raise TripFormatError("no roads near the GPS points: check that track and network cover the same area")
    net = build_network(nodes, raw.arcs[keep], keep.astype(np.int64))
    return Trip(raw.trip_id, idx, lonlat, xy, t, seg, net, len(raw.t) - len(idx), len(raw.arcs), tf)
