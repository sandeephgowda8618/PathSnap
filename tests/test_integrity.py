"""Guards against the ways this project could quietly cheat."""

import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from pathsnap import candidates, decoder, features, network, pipeline
from pathsnap.config import ROOT, load_config
from pathsnap.dataset import label_trip, make_folds, sample_points
from pathsnap.features import build_features
from pathsnap.io import RawTrip, list_trips, load_trip
from pathsnap.pipeline import match_trip

DEMO = list_trips(ROOT / "data" / "demo")
needs_demo = pytest.mark.skipif(not DEMO, reason="demo trips not present")


def test_each_trip_is_in_exactly_one_fold():
    items = [SimpleNamespace(trip_id=f"{i:08d}", ref=np.zeros(100 + 37 * i)) for i in range(80)]
    fold = make_folds(items, 5, 42)
    assert set(fold) == {i.trip_id for i in items} and set(fold.values()) == set(range(5))


def test_predictor_cannot_reach_the_reference_route():
    assert "route" not in RawTrip.__dataclass_fields__
    for mod in (pipeline, features, candidates, decoder, network):
        tree = ast.parse(inspect.getsource(mod))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom | ast.Import) for a in n.names}
        assert not names & {"load_route", "align_route", "labels", "dataset"}, mod.__name__


@needs_demo
def test_result_is_identical_without_the_route_file(bundle, tmp_path):
    src = DEMO[4]
    folder = tmp_path / src.name
    folder.mkdir()
    for ext in ("track", "nodes", "arcs"):
        (folder / f"{src.name}.{ext}").write_bytes((src / f"{src.name}.{ext}").read_bytes())
    a, b = match_trip(load_trip(src), bundle), match_trip(load_trip(folder), bundle)
    np.testing.assert_array_equal(a.arc, b.arc)


@needs_demo
def test_training_and_serving_build_the_same_features(bundle):
    cfg = load_config()
    assert bundle.prepare == cfg.prepare
    lab = label_trip(DEMO[4], cfg)
    m = match_trip(load_trip(DEMO[4]), bundle)
    np.testing.assert_array_equal(lab.x.to_numpy(), build_features(m.trip, m.cands).to_numpy())
    np.testing.assert_array_equal(bundle.predict(lab.x, lab.cands.ptr), m.proba)


@needs_demo
def test_sampling_keeps_whole_groups():
    cfg = load_config()
    lab = label_trip(DEMO[4], cfg)
    s = sample_points([lab], 100, 40.0, 0)
    assert len(s.ptr) == 101 and s.ptr[-1] == len(s.y)
    assert (np.add.reduceat(s.y, s.ptr[:-1]) == 1).all()


@needs_demo
def test_tampered_model_is_refused(bundle, tmp_path):
    bundle.save(tmp_path)
    (tmp_path / "model.txt").write_text((tmp_path / "model.txt").read_text() + " ")
    with pytest.raises(ValueError, match="does not match"):
        type(bundle).load(tmp_path)
