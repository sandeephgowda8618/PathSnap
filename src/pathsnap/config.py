"""Typed configuration. Unknown keys are rejected so a typo cannot silently fall back to a default."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Strict):
    train: Path = Path("../Student folder/train")
    test: Path = Path("data/demo")
    cache: Path = Path("data/cache")
    models: Path = Path("models")
    reports: Path = Path("reports")


class PrepareCfg(_Strict):
    gap_s: float = Field(180.0, gt=0)
    max_speed_ms: float = Field(130.0, gt=0)
    radius_m: float = Field(60.0, gt=0)
    fallback_radius_m: float = Field(250.0, gt=0)
    max_candidates: int = Field(16, ge=1)
    crop_margin_m: float = Field(1500.0, gt=0)


class LabelCfg(_Strict):
    sigma_m: float = Field(8.0, gt=0)
    beta_m: float = Field(10.0, gt=0)
    max_ref_dist_m: float = Field(40.0, gt=0)


class TrainCfg(_Strict):
    folds: int = Field(5, ge=2)
    max_points_per_trip: int = 3000
    tune_folds: int = Field(3, ge=2)
    tune_points_per_trip: int = 800
    tune_trials: int = 30


class DecoderTuneCfg(_Strict):
    tune_trials: int = 60
    tune_points_per_trip: int = 4000


class Config(_Strict):
    seed: int = 42
    paths: Paths = Paths()
    prepare: PrepareCfg = PrepareCfg()
    label: LabelCfg = LabelCfg()
    train: TrainCfg = TrainCfg()
    decoder: DecoderTuneCfg = DecoderTuneCfg()

    def path(self, name: str) -> Path:
        p = getattr(self.paths, name)
        return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    return Config.model_validate(yaml.safe_load(path.read_text()) or {})
