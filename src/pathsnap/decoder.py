"""Hidden Markov model that turns per-point road probabilities into one drivable route.

States       the candidate roads of each point.
Emission     w * log p(road | point), with p from the calibrated classifier.
Transition   -|driven - moved| / beta, where `driven` is the shortest road distance between the two
             positions and `moved` the straight-line GPS distance. Turning back on the spot costs extra metres.
Decoding     Viterbi for the route, forward-backward for the confidence of each point.
Gaps         a new segment, or a step no road can explain, restarts the chain. Points without candidates
             are skipped and stay unmatched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from .candidates import Candidates
from .geo import bounded_dijkstra
from .network import Network, Trip


@dataclass(frozen=True)
class DecoderParams:
    emission_weight: float = 1.0
    beta_m: float = 5.0
    uturn_m: float = 60.0
    floor: float = 1e-6

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Lattice:
    """Road distances between the candidates of consecutive points. Independent of DecoderParams."""

    steps: np.ndarray  # point index of each step (points with candidates)
    start: np.ndarray  # True where a new segment starts
    ptr: np.ndarray  # offsets of the (previous x current) matrices
    driven: np.ndarray
    uturn: np.ndarray
    moved: np.ndarray


@dataclass
class Decoded:
    row: np.ndarray  # chosen candidate row per point, -1 if none
    confidence: np.ndarray  # posterior probability of the chosen road
    chain: np.ndarray  # chain number per point; a new number marks a restart, -1 if unmatched
    breaks: int  # restarts that were not caused by a time gap


@njit(cache=True)
def _logadd(x, y):
    hi, lo = max(x, y), min(x, y)
    return hi if lo == -np.inf else hi + np.log1p(np.exp(lo - hi))


@njit(cache=True)
def _lattice(xy, steps, start, c_ptr, c_arc, c_frac, u, v, length, twin, op, oa):
    n = len(steps)
    ptr = np.zeros(n + 1, np.int64)
    for s in range(1, n):
        size = 0
        if not start[s]:
            i, j = steps[s - 1], steps[s]
            size = (c_ptr[i + 1] - c_ptr[i]) * (c_ptr[j + 1] - c_ptr[j])
        ptr[s + 1] = ptr[s] + size
    driven = np.full(ptr[n], np.inf)
    uturn = np.zeros(ptr[n], np.bool_)
    moved = np.zeros(n)
    nn = len(op) - 1
    dist, touched, pred = np.full(nn, np.inf), np.empty(nn + 1, np.int64), np.empty(nn, np.int64)
    for s in range(1, n):
        if start[s]:
            continue
        i, j = steps[s - 1], steps[s]
        gc = np.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1])
        moved[s] = gc
        limit = min(3.0 * gc + 300.0, 8000.0)
        lo, hi = c_ptr[j], c_ptr[j + 1]
        targets = u[c_arc[lo:hi]]
        for r in range(c_ptr[i], c_ptr[i + 1]):
            x = c_arc[r]
            rest = (1.0 - c_frac[r]) * length[x]
            d = bounded_dijkstra(v[x], targets, limit, op, oa, v, length, dist, touched, pred)
            base = ptr[s] + (r - c_ptr[i]) * (hi - lo)
            for q in range(hi - lo):
                y = c_arc[lo + q]
                off = c_frac[lo + q] * length[y]
                if x == y:
                    step = off - c_frac[r] * length[x]
                    driven[base + q] = step if step >= 0 else -0.5 * step  # GPS jitter while standing still
                else:
                    driven[base + q] = rest + d[q] + off
                    uturn[base + q] = twin[x] == y
    return ptr, driven, uturn, moved


@njit(cache=True)
def _decode(n_points, steps, start, ptr, driven, uturn, moved, c_ptr, logp, beta, penalty):
    n = len(steps)
    row = np.full(n_points, -1, np.int64)
    conf = np.full(n_points, np.nan)
    chain = np.full(n_points, -1, np.int64)
    total = c_ptr[-1]
    score, back = np.empty(total), np.full(total, -1, np.int64)
    fwd, bwd = np.empty(total), np.zeros(total)
    first = np.zeros(n, np.bool_)
    breaks = 0
    for s in range(n):
        j = steps[s]
        lo, hi = c_ptr[j], c_ptr[j + 1]
        linked = False
        if s > 0 and not start[s]:
            i = steps[s - 1]
            pl, ph = c_ptr[i], c_ptr[i + 1]
            w = hi - lo
            for q in range(w):
                best, arg = -np.inf, -1
                for r in range(ph - pl):
                    k = ptr[s] + r * w + q
                    if driven[k] == np.inf:
                        continue
                    tr = -abs(driven[k] + (penalty if uturn[k] else 0.0) - moved[s]) / beta
                    if score[pl + r] + tr > best:
                        best, arg = score[pl + r] + tr, pl + r
                linked = linked or best > -np.inf
                score[lo + q], back[lo + q] = best + logp[lo + q], arg
                m = -np.inf
                for r in range(ph - pl):
                    k = ptr[s] + r * w + q
                    if driven[k] < np.inf:
                        x = fwd[pl + r] - abs(driven[k] + (penalty if uturn[k] else 0.0) - moved[s]) / beta
                        m = _logadd(m, x)
                fwd[lo + q] = m + logp[lo + q]
        if not linked:
            first[s] = True
            if s > 0 and not start[s]:
                breaks += 1
            for r in range(lo, hi):
                score[r], back[r], fwd[r] = logp[r], -1, logp[r]
        top = fwd[lo:hi].max()
        for r in range(lo, hi):
            fwd[r] -= top
    # Backward pass for the posterior, and Viterbi back-tracking.
    pick = -1
    for s in range(n - 1, -1, -1):
        j = steps[s]
        lo, hi = c_ptr[j], c_ptr[j + 1]
        if s == n - 1 or first[s + 1]:
            bwd[lo:hi] = 0.0
            pick = lo + int(np.argmax(score[lo:hi]))
        else:
            nx = steps[s + 1]
            nl, nh = c_ptr[nx], c_ptr[nx + 1]
            w = nh - nl
            for r in range(hi - lo):
                m = -np.inf
                for q in range(w):
                    k = ptr[s + 1] + r * w + q
                    if driven[k] < np.inf:
                        x = bwd[nl + q] + logp[nl + q]
                        x -= abs(driven[k] + (penalty if uturn[k] else 0.0) - moved[s + 1]) / beta
                        m = _logadd(m, x)
                bwd[lo + r] = m
            bwd[lo:hi] -= bwd[lo:hi].max()
        post = fwd[lo:hi] + bwd[lo:hi]
        post = np.exp(post - post.max())
        row[j] = pick
        conf[j] = post[pick - lo] / post.sum()
        pick = back[pick]
    c = -1
    for s in range(n):
        c += first[s]
        chain[steps[s]] = c
    return row, conf, chain, breaks


def build_lattice(trip: Trip, c: Candidates) -> Lattice:
    net = trip.net
    steps = np.flatnonzero(np.diff(c.ptr) > 0)
    start = np.r_[True, np.diff(trip.seg[steps]) != 0][: len(steps)]
    ptr, driven, uturn, moved = _lattice(
        trip.xy,
        steps,
        start,
        c.ptr,
        c.arc,
        c.frac,
        net.u,
        net.v,
        net.length,
        net.twin,
        net.out_ptr,
        net.out_arc,
    )
    return Lattice(steps, start, ptr, driven, uturn, moved)


def decode(n_points: int, c: Candidates, lat: Lattice, proba: np.ndarray, p: DecoderParams) -> Decoded:
    logp = p.emission_weight * np.log(np.maximum(proba, p.floor))
    return Decoded(*_decode(
        n_points, lat.steps, lat.start, lat.ptr, lat.driven, lat.uturn, lat.moved, c.ptr, logp, p.beta_m, p.uturn_m
    ))  # fmt: skip


@njit(cache=True)
def _path(src, dst, limit, op, oa, u, v, length, dist, touched, pred):
    d = bounded_dijkstra(src, np.array([dst]), limit, op, oa, v, length, dist, touched, pred)
    out = [np.int64(0) for _ in range(0)]
    if d[0] == np.inf:
        return False, out
    x = dst
    while x != src:
        out.append(pred[x])
        x = u[pred[x]]
    return True, out[::-1]


def fill_route(net: Network, arcs: np.ndarray, chain: np.ndarray, xy: np.ndarray) -> list[np.ndarray]:
    """Connect the matched roads with shortest paths. Returns one array of local arcs per unbroken piece."""
    nn = net.n_nodes
    buf = (np.full(nn, np.inf), np.empty(nn + 1, np.int64), np.empty(nn, np.int64))
    pieces: list[list[int]] = []
    prev = -1
    for i in np.flatnonzero(arcs >= 0):
        x = int(arcs[i])
        if prev < 0 or chain[i] != chain[prev]:
            pieces.append([x])
        elif x != pieces[-1][-1]:
            last = pieces[-1][-1]
            limit = min(3.0 * float(np.hypot(*(xy[i] - xy[prev]))) + 300.0, 8000.0)
            ok, mid = _path(net.v[last], net.u[x], limit, net.out_ptr, net.out_arc, net.u, net.v, net.length, *buf)
            if ok:
                pieces[-1].extend([int(k) for k in mid] + [x])
            else:
                pieces.append([x])
        prev = i
    return [np.array(p, dtype=np.int64) for p in pieces]
