import itertools

import numpy as np
import pytest
from conftest import arc_of, grid_trip
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from pathsnap.candidates import find_candidates
from pathsnap.config import Config, LabelCfg
from pathsnap.decoder import DecoderParams, build_lattice, decode, fill_route
from pathsnap.features import FEATURES, build_features
from pathsnap.geo import bounded_dijkstra, project
from pathsnap.io import TripFormatError, parse_trip
from pathsnap.labels import align_route
from pathsnap.model import fit_temperature, group_softmax, point_nll
from pathsnap.network import local_projection, prepare_trip
from pathsnap.pipeline import nearest_rows


def drive(*corners, step=10.0, noise=0.0, seed=0):
    pts = [np.array(corners[0], float)]
    for a, b in itertools.pairwise(np.array(corners, float)):
        n = int(np.hypot(*(b - a)) // step)
        pts += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(pts) + np.random.default_rng(seed).normal(0, noise, (len(pts), 2))


# ---------------------------------------------------------------- input


def test_bad_files_are_rejected():
    ok = dict(track=b"1 2 0\n1 2 1", nodes=b"1 2\n1 2.1", arcs=b"0 1")
    parse_trip("x", **ok)
    for key, bad in [("track", b""), ("track", b"a b c"), ("track", b"1 2"), ("arcs", b"0 7"),
                     ("arcs", b"0 0.5"), ("nodes", b"999 2\n1 2")]:  # fmt: skip
        with pytest.raises(TripFormatError):
            parse_trip("x", **{**ok, key: bad})


def test_unknown_setting_is_rejected():
    with pytest.raises(ValueError):
        Config.model_validate({"prepare": {"radius": 3}})


def test_invalid_and_repeated_points_are_dropped_and_sorted(cfg):
    raw = grid_trip([(0, 0), (10, 0), (np.nan, 0), (20, 0), (30, 0), (40, 0)], t=[0, 2, 3, 1, 5, 5])
    trip = prepare_trip(raw, cfg)
    assert trip.obs_idx.tolist() == [0, 3, 1, 4]
    assert trip.dropped == 2


def test_gap_and_jump_start_new_segments(cfg):
    raw = grid_trip([(0, 0), (10, 0), (20, 0), (30, 0), (500, 500)], t=[0, 1, 1000, 1001, 1002])
    assert prepare_trip(raw, cfg).seg.tolist() == [0, 0, 1, 1, 2]


# ---------------------------------------------------------------- geometry


def test_projection_gives_metres():
    from pyproj import Geod

    p = np.array([[77.12, 43.39], [77.27, 43.50], [77.2, 43.45]])
    xy = np.column_stack(local_projection(p).transform(p[:, 0], p[:, 1]))
    want = Geod(ellps="WGS84").inv(*p[0], *p[1])[2]
    assert np.hypot(*(xy[1] - xy[0])) == pytest.approx(want, rel=1e-4)


def test_project_clamps_to_segment():
    assert project(5, 3, 0, 0, 10, 0) == (3.0, 0.5)
    assert project(-3, 4, 0, 0, 10, 0) == (5.0, 0.0)
    assert project(3, 4, 0, 0, 0, 0) == (5.0, 0.0)


def test_shortest_paths_match_scipy(cfg):
    rng = np.random.default_rng(1)
    trip = prepare_trip(grid_trip([(0, 0), (500, 500)], t=[0, 10], oneway=True), cfg)
    net = trip.net
    w = rng.uniform(10, 200, len(net.u))
    want = dijkstra(csr_matrix((w, (net.u, net.v)), shape=(net.n_nodes,) * 2))
    n = net.n_nodes
    buf = np.full(n, np.inf), np.empty(n + 1, np.int64), np.empty(n, np.int64)
    for s in range(n):
        got = bounded_dijkstra(s, np.arange(n), 400.0, net.out_ptr, net.out_arc, net.v, w, *buf)
        np.testing.assert_allclose(got, np.where(want[s] <= 400, want[s], np.inf))
        assert np.isinf(buf[0]).all()


def test_candidates_match_exhaustive_search(cfg):
    raw = grid_trip(np.random.default_rng(3).uniform(0, 500, (40, 2)), t=np.arange(40) * 20.0)
    trip = prepare_trip(raw, cfg)
    c = find_candidates(trip, cfg)
    for i, (x, y) in enumerate(trip.xy):
        d = np.array([project(x, y, *a, *b)[0] for a, b in zip(trip.net.a, trip.net.b, strict=True)])
        got = c.dist[c.ptr[i] : c.ptr[i + 1]]
        np.testing.assert_allclose(got, np.sort(d[d <= cfg.radius_m])[: cfg.max_candidates], atol=1e-9)


# ---------------------------------------------------------------- labels


def test_labels_follow_an_out_and_back_drive(cfg):
    raw = grid_trip(drive((0, 0), (200, 0), (0, 0), noise=2))
    out, back = [arc_of(raw, 0, 1), arc_of(raw, 1, 2)], [arc_of(raw, 2, 1), arc_of(raw, 1, 0)]
    trip = prepare_trip(raw, cfg)
    ref, d, pos = align_route(trip, np.array(out + back), LabelCfg())
    assert ref[5] == out[0] and ref[15] == out[1] and ref[25] == back[0] and ref[35] == back[1]
    assert d.max() < 10


def test_labels_on_a_block_driven_twice(cfg):
    lap = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)]
    raw = grid_trip(drive(*lap, *lap[1:], noise=2))
    ids = [arc_of(raw, 0, 1), arc_of(raw, 1, 7), arc_of(raw, 7, 6), arc_of(raw, 6, 0)]
    _, _, pos = align_route(prepare_trip(raw, cfg), np.array(ids * 2), LabelCfg())
    assert pos[5] == 0 and pos[45] == 4 and pos[75] == 7


# ---------------------------------------------------------------- features


def test_features_are_complete_and_tell_direction(cfg):
    raw = grid_trip(drive((0, 0), (300, 0), noise=1))
    trip = prepare_trip(raw, cfg)
    c = find_candidates(trip, cfg)
    x = build_features(trip, c)
    assert list(x.columns) == FEATURES and len(x) == len(c.arc)
    assert not np.isinf(x.to_numpy()).any()
    east, west = arc_of(raw, 1, 2), arc_of(raw, 2, 1)
    rows = slice(c.ptr[15], c.ptr[16])
    cos = dict(zip(trip.net.arc_id[c.arc[rows]].tolist(), x.cos_3.iloc[rows], strict=True))
    assert cos[east] > 0.9 and cos[west] < -0.9


def test_features_do_not_depend_on_position_on_earth(cfg):
    pts = drive((0, 0), (200, 0), (200, 200), noise=3)
    a, b = grid_trip(pts), grid_trip(pts)
    b.lonlat, b.nodes = b.lonlat + [25, 0], b.nodes + [25, 0]
    xa, xb = (build_features(t, find_candidates(t, cfg)) for t in (prepare_trip(a, cfg), prepare_trip(b, cfg)))
    np.testing.assert_allclose(xa.support, xb.support, atol=0.05)


def test_both_directions_of_a_street_share_a_rank(cfg):
    raw = grid_trip([(50, 5), (60, 5)])
    trip = prepare_trip(raw, cfg)
    x = build_features(trip, find_candidates(trip, cfg))
    assert x["rank"].iloc[:3].tolist() == [0, 0, 2]


def test_nearest_road_baseline_uses_heading_for_direction(cfg):
    raw = grid_trip(drive((300, 0), (0, 0)))
    trip = prepare_trip(raw, cfg)
    c = find_candidates(trip, cfg)
    rows = nearest_rows(c, build_features(trip, c).cos_3.to_numpy())
    assert trip.net.arc_id[c.arc[rows[15]]] == arc_of(raw, 2, 1)


# ---------------------------------------------------------------- probabilities


def test_group_softmax_and_calibration():
    rng = np.random.default_rng(0)
    ptr = np.r_[0, np.cumsum(rng.integers(0, 6, 4000))]
    s = rng.normal(0, 2, ptr[-1])
    p = group_softmax(s, ptr)
    g = np.repeat(np.arange(4000), np.diff(ptr))
    np.testing.assert_allclose(np.bincount(g, p), np.bincount(g) > 0, atol=1e-9)
    y = np.zeros(len(s), int)
    for i in np.flatnonzero(np.diff(ptr)):
        y[rng.choice(np.arange(ptr[i], ptr[i + 1]), p=p[ptr[i] : ptr[i + 1]])] = 1
    t = fit_temperature(s * 3, ptr, y)  # scores three times too confident
    assert t == pytest.approx(3, rel=0.1)
    assert point_nll(s * 3, ptr, y, t) < point_nll(s * 3, ptr, y)


# ---------------------------------------------------------------- decoder


def brute(c, lat, logp, p):
    """Best path and per-point posteriors by listing every possible path."""
    n = len(lat.steps)
    sizes = np.diff(c.ptr)
    scores, paths = [], []
    for path in itertools.product(*[range(k) for k in sizes]):
        s = sum(logp[c.ptr[i] + k] for i, k in enumerate(path))
        for i in range(1, n):
            k = lat.ptr[i] + path[i - 1] * sizes[i] + path[i]
            s -= abs(lat.driven[k] + p.uturn_m * lat.uturn[k] - lat.moved[i]) / p.beta_m
        scores.append(s)
        paths.append(path)
    w = np.exp(np.array(scores) - max(scores))
    paths = np.array(paths)
    best = paths[int(np.argmax(scores))]
    post = [w[paths[:, i] == best[i]].sum() / w.sum() for i in range(n)]
    return c.ptr[:-1] + best, np.array(post)


@pytest.mark.parametrize("seed", range(5))
def test_viterbi_and_confidence_match_brute_force(cfg, seed):
    small = cfg.model_copy(update={"max_candidates": 4})
    rng = np.random.default_rng(seed)
    raw = grid_trip(np.cumsum(rng.normal(30, 25, (6, 2)), 0), t=np.arange(6) * 5.0)
    trip = prepare_trip(raw, small)
    c = find_candidates(trip, small)
    proba = group_softmax(rng.normal(0, 1, len(c.arc)), c.ptr)
    p = DecoderParams(0.8, 20.0, 40.0)
    lat = build_lattice(trip, c)
    got = decode(6, c, lat, proba, p)
    row, conf = brute(c, lat, 0.8 * np.log(proba), p)
    assert got.row.tolist() == row.tolist()
    np.testing.assert_allclose(got.confidence, conf, rtol=1e-6)


def run_uniform(raw, cfg):
    trip = prepare_trip(raw, cfg)
    c = find_candidates(trip, cfg)
    proba = group_softmax(-0.5 * (c.dist / 8) ** 2, c.ptr)
    d = decode(len(trip.xy), c, build_lattice(trip, c), proba, DecoderParams())
    local = np.where(d.row >= 0, c.arc[np.maximum(d.row, 0)], -1)
    return trip, d, local


def test_gap_restarts_without_counting_as_a_break(cfg):
    pts = np.r_[drive((0, 0), (100, 0)), drive((400, 400), (500, 400))]
    t = np.r_[np.arange(11), np.arange(11) + 5000]
    trip, d, local = run_uniform(grid_trip(pts, t), cfg)
    assert d.breaks == 0 and d.chain[0] == 0 and d.chain[-1] == 1
    assert len(fill_route(trip.net, local, d.chain, trip.xy)) == 2


def test_points_far_from_any_road_stay_unmatched(cfg):
    pts = drive((0, 0), (300, 0))
    pts[12] = (120, -900)
    t = np.arange(len(pts)) * 20.0
    _, d, local = run_uniform(grid_trip(pts, t), cfg)
    assert local[12] == -1 and np.isnan(d.confidence[12])
    assert (np.delete(local, 12) >= 0).all()


def test_filled_route_is_drivable(cfg):
    pts = drive((0, 0), (300, 0), (300, 300), noise=4)[::12]
    trip, d, local = run_uniform(grid_trip(pts, np.arange(len(pts)) * 12.0), cfg)
    route = fill_route(trip.net, local, d.chain, trip.xy)
    assert len(route) == 1
    assert (trip.net.v[route[0][:-1]] == trip.net.u[route[0][1:]]).all()
