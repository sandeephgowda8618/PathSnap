"""Small compiled geometry and shortest-path kernels."""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit


@njit(cache=True)
def project(px, py, ax, ay, bx, by):
    """Distance from a point to segment a-b, and the clamped position along it in [0, 1]."""
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    f = 0.0 if l2 < 1e-12 else ((px - ax) * vx + (py - ay) * vy) / l2
    f = min(1.0, max(0.0, f))
    dx, dy = ax + f * vx - px, ay + f * vy - py
    return np.sqrt(dx * dx + dy * dy), f


@njit(cache=True)
def bounded_dijkstra(src, targets, limit, ptr, adj, head, length, dist, touched, pred):
    """Shortest distance from `src` to each target, giving up beyond `limit` metres (inf).

    `dist` must be all inf on entry and is restored before returning, so calls cost only what they visit.
    `pred[node]` holds the arc used to reach the node and stays valid until the next call.
    """
    out = np.full(len(targets), np.inf)
    left = len(targets)
    done = np.zeros(len(targets), np.bool_)
    heap = [(0.0, src)]
    dist[src] = 0.0
    pred[src] = -1
    touched[0] = src
    nt = 1
    while heap and left > 0:
        d, x = heapq.heappop(heap)
        if d > dist[x]:
            continue
        for k in range(len(targets)):
            if not done[k] and targets[k] == x:
                out[k] = d
                done[k] = True
                left -= 1
        for e in range(ptr[x], ptr[x + 1]):
            arc = adj[e]
            y = head[arc]
            nd = d + length[arc]
            if nd <= limit and nd < dist[y]:
                if dist[y] == np.inf:
                    touched[nt] = y
                    nt += 1
                dist[y] = nd
                pred[y] = arc
                heapq.heappush(heap, (nd, y))
    for k in range(nt):
        dist[touched[k]] = np.inf
    return out
