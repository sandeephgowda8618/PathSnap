"""Turn the ordered reference route into one road per GPS point (training and scoring only).

"Nearest road on the route" breaks on loops and out-and-back drives, because the same place is visited
twice. Instead the points are aligned to *positions along* the route with a Viterbi pass: a position is
cheap if it is close to the point and if the distance driven along the route agrees with the distance
the GPS moved. Moving backwards along the route is possible but heavily penalised.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .config import LabelCfg
from .geo import project
from .network import Trip


@njit(cache=True)
def _align(xy, t, seg, a, b, cum, length, sigma, beta, slack, width):
    n, m = len(xy), len(a)
    state = np.full((n, width), -1, np.int64)
    back = np.full((n, width), -1, np.int64)
    dist = np.zeros((n, width))
    prev_cost = np.zeros(width)
    prev_pos = np.zeros(width)
    d, f = np.empty(m), np.empty(m)
    for i in range(n):
        for j in range(m):
            d[j], f[j] = project(xy[i, 0], xy[i, 1], a[j, 0], a[j, 1], b[j, 0], b[j, 1])
        near = np.flatnonzero(d <= d.min() + slack)
        if len(near) > width:
            near = near[np.argsort(d[near])[:width]]
        cost, pos = np.full(width, np.inf), np.zeros(width)
        for k in range(len(near)):
            j = near[k]
            state[i, k], dist[i, k] = j, d[j]
            pos[k] = cum[j] + f[j] * length[j]
            e = min(d[j], 6 * sigma) ** 2 / (2 * sigma * sigma)
            if i == 0:
                cost[k] = e + 0.002 * pos[k]  # mild preference for starting early on the route
                continue
            gc = np.hypot(xy[i, 0] - xy[i - 1, 0], xy[i, 1] - xy[i - 1, 1])
            gap = seg[i] != seg[i - 1] or t[i] - t[i - 1] > 30
            best = np.inf
            for q in range(width):
                if state[i - 1, q] < 0:
                    break
                step = pos[k] - prev_pos[q]
                if step < 0:
                    c = -step / beta + (0.0 if state[i - 1, q] == j else 25.0 + 0.1 * -step)
                elif gap:
                    c = 0.001 * step
                else:
                    c = abs(step - gc) / beta
                if prev_cost[q] + c < best:
                    best = prev_cost[q] + c
                    back[i, k] = q
            cost[k] = best + e
        prev_cost, prev_pos = cost, pos
    path = np.empty(n, np.int64)
    k = int(np.argmin(prev_cost))
    out = np.empty(n)
    for i in range(n - 1, -1, -1):
        path[i], out[i] = state[i, k], dist[i, k]
        k = back[i, k]
    return path, out


def align_route(trip: Trip, route: np.ndarray, cfg: LabelCfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference road (original arc id), distance to it, and position in the route, for each kept point."""
    net = trip.net
    lookup = {int(g): k for k, g in enumerate(net.arc_id)}
    where = np.array([k for k, g in enumerate(route) if int(g) in lookup], dtype=np.int64)
    if len(where) == 0:
        raise ValueError("the reference route is outside the cropped network")
    loc = np.array([lookup[int(route[k])] for k in where], dtype=np.int64)
    a, b, ln = net.a[loc], net.b[loc], net.length[loc]
    jump = np.r_[0.0, np.hypot(*(a[1:] - b[:-1]).T)]  # non-zero only where the route itself is broken
    cum = np.cumsum(jump) + np.r_[0.0, np.cumsum(ln)[:-1]]
    path, d = _align(trip.xy, trip.t, trip.seg, a, b, cum, ln, cfg.sigma_m, cfg.beta_m, 40.0, 64)
    return route[where[path]], d, where[path]
