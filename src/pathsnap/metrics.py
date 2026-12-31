"""Scores for candidates, points and whole routes."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from .network import Network


def candidate_scores(y: np.ndarray, proba: np.ndarray) -> dict:
    """Is this candidate the reference road? Threshold 0.5."""
    pred = proba >= 0.5
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def top1(pred: np.ndarray, ref: np.ndarray) -> float:
    """Share of all points on the reference road. Unmatched points count as wrong."""
    return float((pred == ref).mean())


def continuity(net: Network, arc_id: np.ndarray, seg: np.ndarray, hops: int = 3) -> float:
    """Share of road changes inside a segment that can be driven within `hops` intersections."""
    lookup = {int(g): k for k, g in enumerate(net.arc_id)}
    good = total = 0
    for i in range(1, len(arc_id)):
        p, q = arc_id[i - 1], arc_id[i]
        if seg[i] != seg[i - 1]:
            continue
        total += 1
        if p < 0 or q < 0:
            continue
        x, y = lookup[int(p)], lookup[int(q)]
        if x == y:
            good += 1
            continue
        front, ok = {int(net.v[x])}, False
        for _ in range(hops + 1):
            if int(net.u[y]) in front:
                ok = True
                break
            front |= {int(net.v[k]) for n in front for k in net.out_arc[net.out_ptr[n] : net.out_ptr[n + 1]]}
        good += ok
    return good / total if total else 1.0


def route_overlap(net: Network, pred_local: np.ndarray, ref_ids: np.ndarray) -> dict:
    """Length-weighted precision and recall of the driven roads."""
    ln = dict(zip(net.arc_id.tolist(), net.length.tolist(), strict=True))
    p = {int(net.arc_id[k]) for k in pred_local}
    r = {int(k) for k in ref_ids if int(k) in ln}
    hit = sum(ln[k] for k in p & r)
    pr = hit / max(sum(ln[k] for k in p), 1e-9)
    rc = hit / max(sum(ln[k] for k in r), 1e-9)
    return {"route_precision": pr, "route_recall": rc, "route_f1": 2 * pr * rc / max(pr + rc, 1e-9)}
