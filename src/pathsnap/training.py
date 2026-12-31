"""Train one LightGBM model: baseline CV, Bayesian tuning, calibration, decoder tuning, final fit."""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import optuna

from .config import Config
from .dataset import Labelled, load_partition, make_folds, sample_points
from .decoder import DecoderParams, decode
from .features import FEATURES
from .metrics import candidate_scores, top1
from .model import Bundle, fit_temperature, group_softmax, point_nll
from .pipeline import argmax_rows, rows_to_arcs

BASE = {
    "objective": "binary",
    "metric": "binary_logloss",
    "verbosity": -1,
    "num_threads": 0,
    "bagging_freq": 1,
    "deterministic": True,
    "force_row_wise": True,
}
# LightGBM's own defaults, 100 trees: the honest "untuned" reference.
UNTUNED = {"learning_rate": 0.1, "num_leaves": 31, "min_data_in_leaf": 20, "n_rounds": 100}


def fit(sample, params: dict, seed: int) -> lgb.Booster:
    p = dict(params)
    rounds = int(p.pop("n_rounds"))
    data = lgb.Dataset(sample.x, sample.y, feature_name=FEATURES)
    return lgb.train({**BASE, **p, "seed": seed}, data, rounds)


def out_of_fold(items: list[Labelled], fold: dict, params: dict, cfg: Config) -> dict[str, np.ndarray]:
    """Raw scores for every candidate of every trip, from a model that never saw the trip."""
    scores = {}
    for f in sorted(set(fold.values())):
        tr = [it for it in items if fold[it.trip_id] != f]
        s = sample_points(tr, cfg.train.max_points_per_trip, cfg.label.max_ref_dist_m, cfg.seed)
        model = fit(s, params, cfg.seed)
        for it in items:
            if fold[it.trip_id] == f:
                scores[it.trip_id] = model.predict(it.x.to_numpy(), raw_score=True)
    return scores


def _trusted_rows(it: Labelled, cfg: Config) -> np.ndarray:
    return (it.found & (it.ref_dist <= cfg.label.max_ref_dist_m))[it.cands.point]


def pooled(items, scores, cfg):
    """Scores of trusted points, concatenated, in group form."""
    s, y, size = [], [], []
    for it in items:
        ok = _trusted_rows(it, cfg)
        s.append(scores[it.trip_id][ok])
        y.append(it.y[ok])
        size.append(np.bincount(it.cands.point[ok], minlength=len(it.ref)))
    size = np.concatenate(size)
    return np.concatenate(s), np.r_[0, np.cumsum(size[size > 0])], np.concatenate(y)


def cv_summary(items, fold, scores, temperature, cfg) -> dict:
    rows = []
    for f in sorted(set(fold.values())):
        part = [it for it in items if fold[it.trip_id] == f]
        s, ptr, y = pooled(part, scores, cfg)
        p = group_softmax(s, ptr, temperature)
        m = candidate_scores(y, p)
        m.pop("confusion")
        m["point_nll"] = point_nll(s, ptr, y, temperature)
        hits = [
            (rows_to_arcs(argmax_rows(scores[it.trip_id], it.cands.ptr), it.cands, it.trip) == it.ref)[
                it.ref_dist <= cfg.label.max_ref_dist_m
            ]
            for it in part
        ]
        m["top1"] = float(np.concatenate(hits).mean())
        rows.append(m)
    return {
        "folds": rows,
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
        "std": {k: float(np.std([r[k] for r in rows])) for k in rows[0]},
    }


def tune_model(items, cfg: Config) -> tuple[dict, optuna.Study]:
    """Bayesian search (TPE) for the lowest -log p(reference road) on held-out trips."""
    fold = make_folds(items, cfg.train.tune_folds, cfg.seed + 1)
    parts = []
    for f in range(cfg.train.tune_folds):
        cap, far = cfg.train.tune_points_per_trip, cfg.label.max_ref_dist_m
        tr = sample_points([i for i in items if fold[i.trip_id] != f], cap, far, cfg.seed)
        va = sample_points([i for i in items if fold[i.trip_id] == f], cap, far, cfg.seed)
        parts.append((tr, va))

    def objective(trial: optuna.Trial) -> float:
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
            "path_smooth": trial.suggest_float("path_smooth", 1e-2, 100, log=True),
        }
        nll, rounds = [], []
        for k, (tr, va) in enumerate(parts):
            dtr = lgb.Dataset(tr.x, tr.y, feature_name=FEATURES)
            m = lgb.train(
                {**BASE, **p, "seed": cfg.seed}, dtr, 1500,
                valid_sets=[lgb.Dataset(va.x, va.y, reference=dtr)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )  # fmt: skip
            s = m.predict(va.x, raw_score=True)
            nll.append(point_nll(s, va.ptr, va.y))
            rounds.append(m.best_iteration)
            trial.report(float(np.mean(nll)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("n_rounds", int(np.median(rounds)))
        return float(np.mean(nll))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed, multivariate=True, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
    )
    study.enqueue_trial({
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.7,
        "bagging_fraction": 0.8, "lambda_l1": 0.01, "lambda_l2": 1.0, "path_smooth": 1.0,
    })  # fmt: skip
    study.optimize(objective, n_trials=cfg.train.tune_trials, callbacks=[
        lambda s, t: print(f"  trial {t.number:>2} {t.state.name:<8} best {s.best_value:.4f}", flush=True)
    ])  # fmt: skip
    return {**study.best_params, "n_rounds": study.best_trial.user_attrs["n_rounds"]}, study


def decoded_top1(it: Labelled, proba: np.ndarray, p: DecoderParams, max_dist: float) -> float:
    dec = decode(len(it.ref), it.cands, it.lattice, proba, p)
    ok = it.ref_dist <= max_dist
    return top1(rows_to_arcs(dec.row, it.cands, it.trip)[ok], it.ref[ok])


def tune_decoder(items, proba, cfg: Config) -> tuple[DecoderParams, optuna.Study]:
    """Tune on out-of-fold probabilities: the decoder must learn how wrong the model is on unseen trips."""
    far = cfg.label.max_ref_dist_m
    use = [it for it in items if (it.ref_dist <= far).mean() > 0.5]

    def params(d):
        return DecoderParams(d["emission_weight"], d["beta_m"], d["uturn_m"], 10.0 ** d["log_floor"])

    def objective(trial):
        p = params({
            "emission_weight": trial.suggest_float("emission_weight", 0.05, 2.0, log=True),
            "beta_m": trial.suggest_float("beta_m", 0.5, 30, log=True),
            "uturn_m": trial.suggest_float("uturn_m", 5, 400, log=True),
            "log_floor": trial.suggest_float("log_floor", -9, -2),
        })  # fmt: skip
        return float(np.mean([decoded_top1(it, proba[it.trip_id], p, far) for it in use]))

    d = DecoderParams()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study.enqueue_trial({"emission_weight": d.emission_weight, "beta_m": d.beta_m, "uturn_m": d.uturn_m,
                         "log_floor": -6})  # fmt: skip
    study.optimize(objective, n_trials=cfg.decoder.tune_trials)
    return params(study.best_params), study


def train(cfg: Config) -> Bundle:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    reports = cfg.path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()
    items = load_partition(cfg.path("train"), cfg)
    fold = make_folds(items, cfg.train.folds, cfg.seed)
    print(f"labelled {len(items)} trips, {sum(len(i.ref) for i in items):,} points", flush=True)

    base_scores = out_of_fold(items, fold, UNTUNED, cfg)
    base_t = fit_temperature(*pooled(items, base_scores, cfg))
    base_cv = cv_summary(items, fold, base_scores, base_t, cfg)
    print("untuned CV", {k: round(v, 4) for k, v in base_cv["mean"].items()}, flush=True)

    t0 = time.perf_counter()
    best, study = tune_model(items, cfg)
    tune_s = time.perf_counter() - t0
    study.trials_dataframe().to_csv(reports / "model_tuning_trials.csv", index=False)

    scores = out_of_fold(items, fold, best, cfg)
    temp = fit_temperature(*pooled(items, scores, cfg))
    cv = cv_summary(items, fold, scores, temp, cfg)
    print("tuned CV  ", {k: round(v, 4) for k, v in cv["mean"].items()}, flush=True)

    proba = {it.trip_id: group_softmax(scores[it.trip_id], it.cands.ptr, temp) for it in items}
    dparams, dstudy = tune_decoder(items, proba, cfg)
    dstudy.trials_dataframe().to_csv(reports / "decoder_tuning_trials.csv", index=False)
    print("decoder", dparams, "OOF top-1", round(dstudy.best_value, 4), flush=True)

    s = sample_points(items, cfg.train.max_points_per_trip, cfg.label.max_ref_dist_m, cfg.seed)
    t0 = time.perf_counter()
    final = fit(s, best, cfg.seed)
    fit_s = time.perf_counter() - t0
    meta = {
        "algorithm": "LightGBM binary candidate scorer",
        "params": best,
        "train_trips": len(items),
        "train_points": int(len(s.ptr) - 1),
        "train_rows": int(len(s.y)),
        "seed": cfg.seed,
        "lightgbm": lgb.__version__,
    }
    bundle = Bundle(final, temp, cfg.prepare, dparams, meta)
    bundle.save(cfg.path("models"))
    Bundle(fit(s, UNTUNED, cfg.seed), base_t, cfg.prepare, DecoderParams(), {**meta, "params": UNTUNED}).save(
        cfg.path("cache") / "untuned"
    )
    (reports / "folds.json").write_text(json.dumps(fold, indent=1, sort_keys=True))
    (reports / "training.json").write_text(json.dumps({
        "untuned": {"params": UNTUNED, "temperature": base_t, "cv": base_cv},
        "tuned": {"params": best, "temperature": temp, "cv": cv},
        "decoder": {"params": dparams.to_dict(), "oof_top1_default": dstudy.trials[0].value,
                    "oof_top1": dstudy.best_value, "trials": len(dstudy.trials)},
        "tuning": {"objective": "point NLL on held-out trips", "trials": len(study.trials),
                   "pruned": sum(t.state.name == "PRUNED" for t in study.trials),
                   "best_value": study.best_value, "seconds": round(tune_s, 1)},
        "importance_gain": dict(sorted(zip(FEATURES, final.feature_importance("gain").tolist(), strict=True),
                                       key=lambda kv: -kv[1])),
        "fit_seconds": round(fit_s, 1),
        "total_seconds": round(time.perf_counter() - clock, 1),
    }, indent=2))  # fmt: skip
    return bundle
