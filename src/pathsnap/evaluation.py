"""Score the saved model on the test trips, and draw the results."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .config import Config
from .dataset import label_trip
from .io import list_trips, load_route, load_trip
from .metrics import candidate_scores, continuity, route_overlap, top1
from .model import Bundle, point_nll
from .pipeline import Match, argmax_rows, match_trip, rows_to_arcs


def pieces(net, arcs: np.ndarray) -> np.ndarray:
    """Local indices of the distinct matched roads (used for classifier-only route scores)."""
    lookup = {int(g): k for k, g in enumerate(net.arc_id)}
    return np.array([lookup[int(a)] for a in np.unique(arcs[arcs >= 0])], dtype=np.int64)


def score_match(m: Match, ref: np.ndarray, route: np.ndarray) -> dict:
    net, seg = m.trip.net, m.trip.seg
    driven = np.unique(np.concatenate(m.route)) if m.route else np.zeros(0, np.int64)
    model_only, final = route_overlap(net, pieces(net, m.arc_model), route), route_overlap(net, driven, route)
    return {
        "top1_nearest": top1(rows_to_arcs(m.nearest_row, m.cands, m.trip), ref),
        "top1_model": top1(m.arc_model, ref),
        "top1": top1(m.arc, ref),
        "fixed_by_decoder": int(((m.arc_model != ref) & (m.arc == ref)).sum()),
        "broken_by_decoder": int(((m.arc_model == ref) & (m.arc != ref)).sum()),
        "continuity_model": continuity(net, m.arc_model, seg),
        "continuity": continuity(net, m.arc, seg),
        "breaks": m.decoded.breaks,
        "route_f1_model": model_only["route_f1"],
        **final,
    }


def reliability(conf: np.ndarray, hit: np.ndarray, bins: int = 10, least: int = 50) -> list[dict]:
    """Stated confidence against actual accuracy. Bins with too few points to mean anything join the next one."""
    b = np.clip((conf * bins).astype(int), 0, bins - 1)
    out, group = [], np.zeros(len(conf), bool)
    for k in range(bins):
        group |= b == k
        if group.sum() >= least or (k == bins - 1 and group.any()):
            out.append(
                {
                    "confidence": float(conf[group].mean()),
                    "accuracy": float(hit[group].mean()),
                    "points": int(group.sum()),
                }
            )
            group = np.zeros(len(conf), bool)
    return out


def evaluate(cfg: Config) -> dict:
    bundle = Bundle.load(cfg.path("models"))
    base = Bundle.load(cfg.path("cache") / "untuned")
    folders = list_trips(cfg.path("test"))
    match_trip(load_trip(folders[0]), bundle)  # compile first, so timings reflect a running service
    rows, pool = [], {"tuned": [], "untuned": []}
    conf, hit, base_top1, speed = [], [], [], {"tuned": 0.0, "untuned": 0.0}
    for f in folders:
        lab = label_trip(f, cfg)
        m = match_trip(load_trip(f), bundle)
        rows.append({
            "trip": f.name, "points": len(lab.ref), "miss_rate": float(1 - lab.found.mean()),
            **score_match(m, lab.ref, lab.route), "ms_total": m.timing_ms["total"],
        })  # fmt: skip
        keep = lab.found[lab.cands.point]
        for name, b in (("tuned", bundle), ("untuned", base)):
            t0 = time.perf_counter()
            p = b.predict(lab.x, lab.cands.ptr)
            speed[name] += time.perf_counter() - t0
            pool[name].append((lab.y, p, np.log(np.maximum(p, 1e-30))[keep], lab.y[keep],
                               np.diff(lab.cands.ptr)[lab.found]))  # fmt: skip
            if name == "untuned":
                arcs = rows_to_arcs(argmax_rows(p, lab.cands.ptr), lab.cands, lab.trip)
                base_top1.append(arcs == lab.ref)
        ok = m.arc >= 0
        conf.append(m.decoded.confidence[ok])
        hit.append((m.arc == lab.ref)[ok])
    df = pd.DataFrame(rows)
    n = df.points.sum()
    models = {}
    for name, parts in pool.items():
        y, p, s, ys, size = (np.concatenate(z) for z in zip(*parts, strict=True))
        models[name] = {**candidate_scores(y, p), "point_nll": point_nll(s, np.r_[0, np.cumsum(size)], ys),
                        "ms_per_1000_points": speed[name] / n * 1e6}  # fmt: skip
    models["tuned"]["top1"] = float((df.top1_model * df.points).sum() / n)
    models["untuned"]["top1"] = float(np.concatenate(base_top1).mean())
    weighted = {
        c: float((df[c] * df.points).sum() / n)
        for c in ("top1_nearest", "top1_model", "top1", "miss_rate", "continuity_model", "continuity")
    }
    out = {
        "partition": "10 test trips",
        "points": int(n),
        "pooled": weighted,
        "trip_mean": {
            c: float(df[c].mean())
            for c in (
                "top1_nearest",
                "top1_model",
                "top1",
                "route_f1_model",
                "route_precision",
                "route_recall",
                "route_f1",
            )
        },
        "fixed_by_decoder": int(df.fixed_by_decoder.sum()),
        "broken_by_decoder": int(df.broken_by_decoder.sum()),
        "breaks": int(df.breaks.sum()),
        "ms_per_1000_points": float(df.ms_total.sum() / n * 1000),
        "models": models,
        "reliability": reliability(np.concatenate(conf), np.concatenate(hit)),
        "trips": rows,
    }
    reports = cfg.path("reports")
    (reports / "evaluation.json").write_text(json.dumps(out, indent=2))
    df.round(4).to_csv(reports / "evaluation_trips.csv", index=False)
    plots(cfg, out)
    show = ["trip", "points", "miss_rate", "top1_model", "top1", "continuity", "route_f1", "ms_total"]
    print(df[show].round(4).to_string(index=False))
    print(json.dumps({"pooled": weighted, "trip_mean": out["trip_mean"]}, indent=1))
    return out


def plots(cfg: Config, ev: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = cfg.path("reports") / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    ink, soft = "#0b6e4f", "#b9c4c0"
    tr = json.loads((cfg.path("reports") / "training.json").read_text())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = pd.DataFrame(ev["trips"]).sort_values("top1")
    y = np.arange(len(t))
    ax.hlines(y, t.top1_model, t.top1, color=soft, lw=3)
    ax.scatter(t.top1_model, y, color="#d1495b", label="Model alone", zorder=3)
    ax.scatter(t.top1, y, color=ink, label="Model + Viterbi", zorder=3)
    ax.set(yticks=y, yticklabels=t.trip, xlabel="Share of points on the right road", title="Test trips")
    ax.legend(frameon=False)
    fig.savefig(folder / "test_trips.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 5))
    imp = list(tr["importance_gain"].items())[:15][::-1]
    total = sum(tr["importance_gain"].values())
    ax.barh([k for k, _ in imp], [100 * v / total for _, v in imp], color=ink)
    ax.set(xlabel="Share of total split gain (%)", title="What the model relies on")
    fig.savefig(folder / "importance.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(5, 5))
    r = ev["reliability"]
    ax.plot([0, 1], [0, 1], color=soft, ls="--")
    ax.plot([x["confidence"] for x in r], [x["accuracy"] for x in r], "o-", color=ink)
    ax.set(xlabel="Stated confidence", ylabel="Actual accuracy", title="Confidence check, test trips")
    fig.savefig(folder / "reliability.png", dpi=150, bbox_inches="tight")

    trials = pd.read_csv(cfg.path("reports") / "model_tuning_trials.csv")
    done = trials[trials.state == "COMPLETE"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(done.number, done.value, color=soft, label="Trial")
    ax.step(done.number, done.value.cummin(), where="post", color=ink, label="Best so far")
    ax.set(xlabel="Trial", ylabel="Held-out loss", title="Bayesian search")
    ax.legend(frameon=False)
    fig.savefig(folder / "tuning.png", dpi=150, bbox_inches="tight")

    cm = np.array(ev["models"]["tuned"]["confusion"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Greens", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:,}\n{share:.1%}", ha="center", va="center",
                    color="white" if share > 0.5 else "black")  # fmt: skip
    names = ["other road", "right road"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted",
        ylabel="Actual",
    )
    fig.savefig(folder / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def write_maps(cfg: Config) -> None:
    """Interactive Folium maps: GPS, nearby roads, reference route and predicted route."""
    import folium

    bundle = Bundle.load(cfg.path("models"))
    out = cfg.path("reports") / "maps"
    out.mkdir(parents=True, exist_ok=True)
    for f in list_trips(cfg.path("test")):
        raw = load_trip(f)
        m = match_trip(raw, bundle)
        route = load_route(f, len(raw.arcs))
        line = lambda ids: [  # noqa: E731, B023
            [[raw.nodes[n][1], raw.nodes[n][0]] for n in raw.arcs[a]]  # noqa: B023
            for a in ids
        ]
        gps = m.trip.lonlat[:, ::-1].tolist()
        fmap = folium.Map(location=gps[len(gps) // 2], zoom_start=14, tiles="OpenStreetMap")
        near = np.unique(m.trip.net.arc_id[m.cands.arc])
        wrong = m.trip.net.arc_id[np.concatenate(m.route)] if m.route else []
        for name, ids, color, w, on in (
            ("Nearby roads", near, "#9aa5a1", 1, False),
            ("Reference route", route, "#e0a100", 9, True),
            ("Predicted route", wrong, "#0b6e4f", 4, True),
        ):
            layer = folium.FeatureGroup(name=f'<span style="color:{color}">{name}</span>', show=on).add_to(fmap)
            folium.PolyLine(line(ids), color=color, weight=w, opacity=0.8).add_to(layer)
        layer = folium.FeatureGroup(name='<span style="color:#d1495b">GPS points</span>').add_to(fmap)
        for p in gps[:: max(1, len(gps) // 1500)]:
            folium.CircleMarker(p, radius=2, color="#d1495b", weight=1).add_to(layer)
        folium.LayerControl(collapsed=False).add_to(fmap)
        fmap.fit_bounds([np.min(gps, 0).tolist(), np.max(gps, 0).tolist()])
        fmap.save(out / f"{f.name}.html")
        print("wrote", out / f"{f.name}.html")
