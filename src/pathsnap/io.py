"""Read and validate the raw .track / .nodes / .arcs / .route files."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class TripFormatError(ValueError):
    """The input files cannot be interpreted as a trip."""


@dataclass
class RawTrip:
    """A trip as supplied. It deliberately has no field for the reference route."""

    trip_id: str
    lonlat: np.ndarray  # (N, 2) degrees
    t: np.ndarray  # (N,) seconds
    nodes: np.ndarray  # (M, 2) degrees
    arcs: np.ndarray  # (E, 2) node ids


def _table(source: Path | bytes, cols: int, name: str) -> np.ndarray:
    buf = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        df = pd.read_csv(buf, sep=r"\s+", header=None, dtype=float)
    except pd.errors.EmptyDataError as e:
        raise TripFormatError(f"{name} is empty") from e
    except (ValueError, pd.errors.ParserError) as e:
        raise TripFormatError(f"{name} must hold only numbers in {cols} columns") from e
    if df.shape[1] != cols:
        raise TripFormatError(f"{name} must have {cols} columns, found {df.shape[1]}")
    return df.to_numpy()


def parse_trip(trip_id: str, track: Path | bytes, nodes: Path | bytes, arcs: Path | bytes) -> RawTrip:
    tr = _table(track, 3, ".track")
    nd = _table(nodes, 2, ".nodes")
    ar = _table(arcs, 2, ".arcs")
    if not np.isfinite(nd).all() or (np.abs(nd) > [180, 90]).any():
        raise TripFormatError(".nodes holds coordinates outside longitude/latitude range")
    if not np.isfinite(ar).all() or (ar != np.floor(ar)).any() or ar.min() < 0 or ar.max() >= len(nd):
        raise TripFormatError(".arcs refers to nodes that do not exist")
    return RawTrip(trip_id, tr[:, :2], tr[:, 2], nd, ar.astype(np.int64))


def load_trip(folder: Path) -> RawTrip:
    i = folder.name
    files = [folder / f"{i}.{ext}" for ext in ("track", "nodes", "arcs")]
    for f in files:
        if not f.exists():
            raise TripFormatError(f"missing file {f.name}")
    return parse_trip(i, *files)


def load_route(folder: Path, n_arcs: int) -> np.ndarray:
    """Reference route. Used by training and scoring only, never by the predictor."""
    r = _table(folder / f"{folder.name}.route", 1, ".route")[:, 0].astype(np.int64)
    if r.min() < 0 or r.max() >= n_arcs:
        raise TripFormatError(".route refers to roads that do not exist")
    return r


def list_trips(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / f"{p.name}.track").exists())
