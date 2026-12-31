import json

import pytest
from conftest import grid_trip
from fastapi.testclient import TestClient

from pathsnap.api.main import app
from pathsnap.config import ROOT

TRIP = "00000052"
DEMO = ROOT / "data" / "demo" / TRIP


@pytest.fixture(scope="module")
def client(bundle):
    if not DEMO.exists():
        pytest.skip("demo trips not present")
    with TestClient(app) as c:
        yield c


def files(**override):
    out = {k: (f"x.{k}", (DEMO / f"{TRIP}.{k}").read_bytes()) for k in ("track", "nodes", "arcs")}
    return {**out, **{k: (f"x.{k}", v) for k, v in override.items()}}


def test_health_and_trips(client):
    assert client.get("/api/health").json()["status"] == "ok"
    trips = client.get("/api/trips").json()
    assert len(trips) == 10 and {"id", "points", "center"} <= set(trips[0])


def test_match_payload_lines_up(client):
    r = client.post("/api/match", json={"trip_id": TRIP}).json()
    n = r["summary"]["points"]
    assert all(len(r["points"][k]) == n for k in ("t", "gps", "snapped", "road", "confidence", "nearest_road"))
    assert r["evaluation"]["top1"] > 0.9
    assert all(0 <= c <= 1 for c in r["points"]["confidence"] if c is not None)


def test_reference_route_never_leaves_the_server(client):
    text = client.post("/api/match", json={"trip_id": TRIP}).text
    keys = set()

    def walk(x):
        if isinstance(x, dict):
            keys.update(x)
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x[:50]]

    walk(json.loads(text))
    assert not {k for k in keys if "ref" in k or "truth" in k or "label" in k}


def test_all_ten_trips_match(client):
    for t in client.get("/api/trips").json():
        r = client.post("/api/match", json={"trip_id": t["id"]})
        assert r.status_code == 200 and r.json()["route"], t["id"]


def test_upload_equals_known_trip(client):
    up = client.post("/api/match/upload", files=files()).json()
    known = client.post("/api/match", json={"trip_id": TRIP}).json()
    assert up["points"]["road"] == known["points"]["road"] and up["evaluation"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"track": b""},
        {"track": b"hello"},
        {"track": b"1 2 3"},
        {"arcs": b"0 99999999"},
        {"track": b"0 0 0\n0 0.001 1"},
        {"nodes": b"\xff\xfe\x00"},
    ],
)
def test_bad_uploads_explain_themselves(client, bad):
    r = client.post("/api/match/upload", files=files(**bad))
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_unknown_or_malformed_trip(client):
    assert client.post("/api/match", json={"trip_id": "99999999"}).status_code == 404
    assert client.post("/api/match", json={"trip_id": "../../etc"}).status_code == 422


def test_small_grid_upload(client):
    raw = grid_trip([(x, 2) for x in range(0, 300, 10)])
    text = {
        "track": "\n".join(f"{a} {b} {t}" for (a, b), t in zip(raw.lonlat, raw.t, strict=True)),
        "nodes": "\n".join(f"{a} {b}" for a, b in raw.nodes),
        "arcs": "\n".join(f"{a} {b}" for a, b in raw.arcs),
    }
    r = client.post("/api/match/upload", files={k: (k, v.encode()) for k, v in text.items()}).json()
    assert r["summary"]["route_pieces"] == 1 and r["summary"]["unmatched_points"] == 0
