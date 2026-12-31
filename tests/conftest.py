import numpy as np
import pytest

from pathsnap.config import ROOT, PrepareCfg
from pathsnap.io import RawTrip
from pathsnap.model import Bundle

LON, LAT, M_LAT = 10.0, 50.0, 111_229.0
M_LON = 71_696.0


def grid_trip(points_m, t=None, n=6, block=100.0, trip_id="grid", oneway=False):
    """A square street grid (every street two-way unless told otherwise) plus GPS points in metres."""
    xy = np.array([(x * block, y * block) for y in range(n) for x in range(n)], float)
    arcs = []
    for y in range(n):
        for x in range(n):
            k = y * n + x
            if x + 1 < n:
                arcs += [(k, k + 1)] + ([] if oneway else [(k + 1, k)])
            if y + 1 < n:
                arcs += [(k, k + n)] + ([] if oneway else [(k + n, k)])
    to_deg = lambda p: np.asarray(p, float) / [M_LON, M_LAT] + [LON, LAT]  # noqa: E731
    pts = np.asarray(points_m, float)
    t = np.arange(len(pts), dtype=float) if t is None else np.asarray(t, float)
    return RawTrip(trip_id, to_deg(pts), t, to_deg(xy), np.array(arcs, dtype=np.int64))


def arc_of(raw, a, b):
    return int(np.flatnonzero((raw.arcs == [a, b]).all(1))[0])


@pytest.fixture
def cfg():
    return PrepareCfg()


@pytest.fixture(scope="session")
def bundle():
    if not (ROOT / "models" / "bundle.json").exists():
        pytest.skip("no trained model")
    return Bundle.load(ROOT / "models")
