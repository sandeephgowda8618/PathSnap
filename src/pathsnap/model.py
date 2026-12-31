"""LightGBM candidate scorer with temperature calibration, and the saved bundle.

The booster scores each candidate on its own. A softmax over the candidates of one point then turns the
scores into "which of these roads is it", and one temperature, fitted on out-of-fold scores, calibrates it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .config import PrepareCfg
from .decoder import DecoderParams
from .features import FEATURES


def group_softmax(score: np.ndarray, ptr: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(score, float) / temperature
    size = np.diff(ptr)
    starts = ptr[:-1][size > 0]
    g = np.repeat(np.arange(len(starts)), size[size > 0])
    if len(z) == 0:
        return z
    e = np.exp(z - np.maximum.reduceat(z, starts)[g])
    return e / np.add.reduceat(e, starts)[g]


def point_nll(score: np.ndarray, ptr: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    """Mean -log p(reference road) over points whose reference road is a candidate."""
    return float(-np.log(np.maximum(group_softmax(score, ptr, temperature)[y == 1], 1e-12)).mean())


def fit_temperature(score: np.ndarray, ptr: np.ndarray, y: np.ndarray) -> float:
    r = minimize_scalar(lambda s: point_nll(score, ptr, y, np.exp(s)), bounds=(-2.5, 2.5), method="bounded")
    return float(np.exp(r.x))


@dataclass
class Bundle:
    """Everything inference needs. Written as text and JSON, so loading it cannot execute code."""

    booster: lgb.Booster
    temperature: float
    prepare: PrepareCfg
    decoder: DecoderParams
    meta: dict

    def predict(self, x: pd.DataFrame, ptr: np.ndarray) -> np.ndarray:
        if list(x.columns) != self.booster.feature_name():
            raise ValueError("feature columns do not match the trained model")
        if len(x) == 0:
            return np.zeros(0)
        return group_softmax(self.booster.predict(x.to_numpy(), raw_score=True), ptr, self.temperature)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        text = self.booster.model_to_string()
        (folder / "model.txt").write_text(text)
        (folder / "bundle.json").write_text(json.dumps({
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "features": FEATURES,
            "temperature": self.temperature,
            "prepare": self.prepare.model_dump(),
            "decoder": self.decoder.to_dict(),
            "meta": self.meta,
        }, indent=2))  # fmt: skip

    @classmethod
    def load(cls, folder: Path) -> Bundle:
        text = (folder / "model.txt").read_text()
        d = json.loads((folder / "bundle.json").read_text())
        if hashlib.sha256(text.encode()).hexdigest() != d["sha256"]:
            raise ValueError("model.txt does not match bundle.json")
        if d["features"] != FEATURES:
            raise ValueError("the bundle was trained with different features than this code builds")
        return cls(lgb.Booster(model_str=text), d["temperature"], PrepareCfg(**d["prepare"]),
                   DecoderParams(**d["decoder"]), d["meta"])  # fmt: skip
