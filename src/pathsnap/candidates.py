"""Find the roads each GPS point could be on."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from .config import PrepareCfg
from .geo import project
from .network import Trip

_STEP = 25.0  # arcs are sampled at this spacing, so a sample is never more than 12.5 m from any point on them


@dataclass
class Candidates:
    ptr: np.ndarray  # candidates of point i are rows ptr[i]:ptr[i + 1]
    arc: np.ndarray  # local arc index
    dist: np.ndarray
    frac: np.ndarray  # position along the arc in [0, 1]

    @property
    def point(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.ptr) - 1), np.diff(self.ptr))


@njit(cache=True)
def _exact(xy, hits, ptr, a, b, twin, radius, k_max):
    n = len(xy)
    o_ptr = np.zeros(n + 1, np.int64)
    arc, dist, frac = np.empty(n * k_max, np.int64), np.empty(n * k_max), np.empty(n * k_max)
    m = 0
    for i in range(n):
        ids = np.unique(hits[ptr[i] : ptr[i + 1]])
        d, f = np.empty(len(ids)), np.empty(len(ids))
        for k in range(len(ids)):
            j = ids[k]
            d[k], f[k] = project(xy[i, 0], xy[i, 1], a[j, 0], a[j, 1], b[j, 0], b[j, 1])
        got = 0
        for k in np.argsort(np.round(d, 3), kind="mergesort"):
            if d[k] > radius or got == k_max:
                break
            arc[m], dist[m], frac[m] = ids[k], d[k], f[k]
            m += 1
            got += 1
        o_ptr[i + 1] = m
    return o_ptr, arc[:m].copy(), dist[:m].copy(), frac[:m].copy()


def _search(xy, tree, owner, net, radius, k_max):
    lists = tree.query_ball_point(xy, radius + _STEP / 2, return_sorted=False, workers=-1)
    ptr = np.r_[0, np.cumsum([len(x) for x in lists])].astype(np.int64)
    flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists]) if ptr[-1] else np.zeros(0, np.int64)
    return _exact(xy, owner[flat], ptr, net.a, net.b, net.twin, radius, k_max)


def find_candidates(trip: Trip, cfg: PrepareCfg) -> Candidates:
    net, xy = trip.net, trip.xy
    n_s = np.ceil(net.length / _STEP).astype(np.int64) + 1
    owner = np.repeat(np.arange(len(net.length)), n_s)
    k = np.arange(len(owner)) - np.repeat(np.r_[0, np.cumsum(n_s)[:-1]], n_s)
    f = (k / np.repeat(np.maximum(n_s - 1, 1), n_s))[:, None]
    tree = cKDTree(net.a[owner] * (1 - f) + net.b[owner] * f)

    ptr, arc, dist, frac = _search(xy, tree, owner, net, cfg.radius_m, cfg.max_candidates)
    empty = np.flatnonzero(np.diff(ptr) == 0)
    if len(empty):  # e.g. a shifted map: look further, but only for these points
        p2, a2, d2, f2 = _search(xy[empty], tree, owner, net, cfg.fallback_radius_m, cfg.max_candidates)
        pt = np.r_[np.repeat(np.arange(len(xy)), np.diff(ptr)), np.repeat(empty, np.diff(p2))]
        order = np.argsort(pt, kind="stable")
        arc, dist, frac = np.r_[arc, a2][order], np.r_[dist, d2][order], np.r_[frac, f2][order]
        ptr = np.r_[0, np.cumsum(np.bincount(pt, minlength=len(xy)))].astype(np.int64)
    return Candidates(ptr, arc, dist, frac)
