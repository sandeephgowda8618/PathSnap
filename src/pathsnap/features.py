"""Features for one (GPS point, candidate road) pair.

The same function serves training and the API, so the two cannot drift apart. It takes no reference route.
The whole trip is available when a trip is matched, so features look both backwards and forwards in time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from .candidates import Candidates
from .geo import project
from .network import Trip

POINT_FEATURES = ["speed", "dt_prev", "dt_next", "move_3", "move_8", "turn", "wiggle", "n_cand", "noise"]
PAIR_FEATURES = [
    "dist", "frac", "clamped", "length", "one_way", "out_deg", "in_deg",
    "cos_1", "cos_3", "cos_8", "cos_past", "cos_future",
    "near_fwd", "near_bwd", "far_fwd", "far_bwd",
]  # fmt: skip
RELATIVE = [
    "dist",
    "cos_3",
    "cos_past",
    "cos_future",
    "near_fwd",
    "near_bwd",
    "far_fwd",
    "far_bwd",
    "support",
]
FEATURES = POINT_FEATURES + PAIR_FEATURES + ["support", "rank"] + [f"{c}_gap" for c in RELATIVE]
_NEAR, _FAR = 20.0, 60.0  # metres of travel used to look around


@njit(cache=True)
def _travel_index(xy, seg, metres, step):
    """First point before/after each point that lies at least `metres` away, or -1."""
    n = len(xy)
    out = np.full(n, -1, np.int64)
    for i in range(n):
        j = i + step
        while 0 <= j < n and seg[j] == seg[i] and abs(j - i) <= 400:
            if np.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]) >= metres:
                out[i] = j
                break
            j += step
    return out


@njit(cache=True)
def _reach_dist(px, py, arc, limit, ptr, adj, end, a, b, length, twin, cur, seen, stamp):
    """Smallest distance from a point to any road reachable from `arc` within `limit` metres.

    `end`/`adj` describe the direction of travel, so the same code looks ahead and behind. Turning straight
    back onto the opposite lane is excluded, which is what separates the two directions of a road.
    """
    best, _ = project(px, py, a[arc, 0], a[arc, 1], b[arc, 0], b[arc, 1])
    cur_n, head = 1, 0
    cur[0] = arc
    seen[arc] = stamp
    used = np.zeros(256)
    while head < cur_n:
        x, base = cur[head], used[head]
        head += 1
        if base > limit:
            continue
        for e in range(ptr[end[x]], ptr[end[x] + 1]):
            y = adj[e]
            if seen[y] == stamp or y == twin[x] or cur_n >= 256:
                continue
            seen[y] = stamp
            d, _ = project(px, py, a[y, 0], a[y, 1], b[y, 0], b[y, 1])
            best = min(best, d)
            cur[cur_n] = y
            used[cur_n] = base + length[y]
            cur_n += 1
    return best


@njit(cache=True)
def _pairs(xy, seg, c_ptr, c_arc, c_dist, c_frac, a, b, u, v, length, twin, op, oa, ip, ia, idx, limits):
    m = len(c_arc)
    out = np.full((m, 16), np.nan)
    n = len(xy)
    seen = np.zeros(len(a), np.int64)
    cur = np.empty(256, np.int64)
    stamp = 0
    for i in range(n):
        for r in range(c_ptr[i], c_ptr[i + 1]):
            j = c_arc[r]
            ux, uy = (b[j, 0] - a[j, 0]) / length[j], (b[j, 1] - a[j, 1]) / length[j]
            o = out[r]
            o[0], o[1] = c_dist[r], c_frac[r]
            o[2] = 1.0 if c_frac[r] <= 0.0 or c_frac[r] >= 1.0 else 0.0
            o[3], o[4] = length[j], 1.0 if twin[j] < 0 else 0.0
            o[5], o[6] = op[v[j] + 1] - op[v[j]], ip[u[j] + 1] - ip[u[j]]
            for q, w in enumerate((1, 3, 8)):
                lo, hi = max(i - w, 0), min(i + w, n - 1)
                while seg[lo] != seg[i]:
                    lo += 1
                while seg[hi] != seg[i]:
                    hi -= 1
                dx, dy = xy[hi, 0] - xy[lo, 0], xy[hi, 1] - xy[lo, 1]
                s = np.hypot(dx, dy)
                if s > 0.5:
                    o[7 + q] = (dx * ux + dy * uy) / s
            p, f = idx[0, i], idx[1, i]
            if p >= 0:
                dx, dy = xy[i, 0] - xy[p, 0], xy[i, 1] - xy[p, 1]
                o[10] = (dx * ux + dy * uy) / np.hypot(dx, dy)
            if f >= 0:
                dx, dy = xy[f, 0] - xy[i, 0], xy[f, 1] - xy[i, 1]
                o[11] = (dx * ux + dy * uy) / np.hypot(dx, dy)
            for q in range(2):
                p, f = idx[2 * q, i], idx[2 * q + 1, i]
                if f >= 0:
                    stamp += 1
                    s = np.hypot(xy[f, 0] - xy[i, 0], xy[f, 1] - xy[i, 1])
                    lim = min(1.5 * s + limits[q], 400.0) - (1 - c_frac[r]) * length[j]
                    o[12 + 2 * q] = _reach_dist(
                        xy[f, 0], xy[f, 1], j, lim, op, oa, v, a, b, length, twin, cur, seen, stamp
                    )
                if p >= 0:
                    stamp += 1
                    s = np.hypot(xy[p, 0] - xy[i, 0], xy[p, 1] - xy[i, 1])
                    lim = min(1.5 * s + limits[q], 400.0) - c_frac[r] * length[j]
                    o[13 + 2 * q] = _reach_dist(
                        xy[p, 0], xy[p, 1], j, lim, ip, ia, u, a, b, length, twin, cur, seen, stamp
                    )
    return out


def _point_table(trip: Trip, c: Candidates, idx: np.ndarray) -> pd.DataFrame:
    xy, t, seg, n = trip.xy, trip.t, trip.seg, len(trip.xy)
    i = np.arange(n)
    same = np.r_[False, seg[1:] == seg[:-1]]
    step = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T)]
    dt = np.r_[np.nan, np.diff(t)]
    first, last = np.searchsorted(seg, seg), np.searchsorted(seg, seg, side="right") - 1

    def window(w):
        lo, hi = np.maximum(i - w, first), np.minimum(i + w, last)
        return lo, hi, np.hypot(*(xy[hi] - xy[lo]).T)

    lo1, hi1, m1 = window(1)
    lo8, hi8, m8 = window(8)
    walked = np.cumsum(np.where(same, step, 0.0))
    p, f = idx[0], idx[1]
    both = (p >= 0) & (f >= 0)
    h1, h2 = xy - xy[p], xy[f] - xy
    turn = np.where(both, np.abs(np.arctan2(h1[:, 0] * h2[:, 1] - h1[:, 1] * h2[:, 0], (h1 * h2).sum(1))), np.nan)
    nearest = np.where(np.diff(c.ptr) > 0, c.dist[np.minimum(c.ptr[:-1], max(len(c.dist) - 1, 0))], np.nan)
    noise = pd.Series(nearest).rolling(31, center=True, min_periods=1).median().to_numpy()
    return pd.DataFrame({
        "speed": m1 / np.maximum(t[hi1] - t[lo1], 1e-3),
        "dt_prev": np.where(same, dt, np.nan),
        "dt_next": np.r_[np.where(same, dt, np.nan)[1:], np.nan],
        "move_3": window(3)[2],
        "move_8": m8,
        "turn": turn,
        "wiggle": m8 / np.maximum(walked[hi8] - walked[lo8], 1.0),
        "n_cand": np.diff(c.ptr).astype(float),
        "noise": noise,
    })  # fmt: skip


def build_features(trip: Trip, c: Candidates) -> pd.DataFrame:
    """One row per candidate, columns exactly FEATURES, float32."""
    net = trip.net
    idx = np.stack([
        _travel_index(trip.xy, trip.seg, _NEAR, -1), _travel_index(trip.xy, trip.seg, _NEAR, 1),
        _travel_index(trip.xy, trip.seg, _FAR, -1), _travel_index(trip.xy, trip.seg, _FAR, 1),
    ])  # fmt: skip
    pairs = _pairs(
        trip.xy, trip.seg, c.ptr, c.arc, c.dist, c.frac, net.a, net.b, net.u, net.v, net.length, net.twin,
        net.out_ptr, net.out_arc, net.in_ptr, net.in_arc, idx, np.array([25.0, 40.0]),
    )  # fmt: skip
    df = pd.DataFrame(pairs, columns=PAIR_FEATURES)
    point = c.point
    pts = _point_table(trip, c, idx)
    for col in POINT_FEATURES:
        df[col] = pts[col].to_numpy()[point]
    df["support"] = df[["dist", "near_fwd", "near_bwd", "far_fwd", "far_bwd"]].mean(axis=1)
    g = df.groupby(point, sort=False)
    # Both directions of a street are equally far away, so they must share a rank.
    df["rank"] = df["dist"].round(3).groupby(point, sort=False).rank(method="min") - 1
    for col in RELATIVE:
        best = g[col].transform("max" if col.startswith("cos") else "min")
        df[f"{col}_gap"] = df[col] - best
    return df[FEATURES].astype(np.float32)
