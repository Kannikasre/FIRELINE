"""The user uploads their own files, cleans them on the Data page, and uses them in Command (terrain) and Blackout (packets)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fireline.api import data_routes
from fireline.api.app import app
from fireline.core.config import ROOT

RAW = ROOT / "data" / "raw" / "blackout"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRELINE_STORE", str(tmp_path / "store"))
    data_routes.reset_state()
    yield TestClient(app)
    data_routes.reset_state()


def upload(c: TestClient, name: str, df: pd.DataFrame) -> str:
    r = c.put("/api/data/upload", params={"filename": name}, content=df.to_csv(index=False).encode())
    assert r.status_code == 201, r.text
    return r.json()["created"][0]["id"]


def clean(c: TestClient, ds: str, checkpoint=None) -> str:
    rid = c.post(f"/api/data/datasets/{ds}/clean", json={"checkpoint": checkpoint} if checkpoint else {}).json()["run_id"]
    for _ in range(300):
        run = c.get(f"/api/data/runs/{rid}").json()
        if run["status"] in ("done", "error"):
            assert run["status"] == "done", run
            return rid
        time.sleep(0.1)
    raise AssertionError("cleaning did not finish")


def test_uploaded_terrain_becomes_a_runnable_session(client):
    t = pd.read_csv(RAW / "core_reference" / "terrain.csv")
    t["elevation"] = t["elevation"] + 300 * np.sin(t["x_m"] / 800)          # the user's own (different) terrain
    ds = upload(client, "my_terrain.csv", t)
    rid = clean(client, ds)
    meta = client.get("/api/core/meta", params={"terrain_run": rid}).json()
    assert meta["source"]["kind"] == "your uploaded terrain" and meta["source"]["burnable_cells"] > 1000
    built_in = client.get("/api/core/meta").json()
    assert meta["elevation_b64"] != built_in["elevation_b64"]
    r = client.post("/api/core/sessions", json={"seed": 2, "strategy": "S1", "terrain_run": rid})
    assert r.status_code == 201
    from fireline.api.core_routes import SESSIONS
    s = SESSIONS[r.json()["id"]]
    for _ in range(3):
        s.step()
    assert s.t == 3 and s.env is not None and abs(float(s.env.elevation.max()) - 2343.32) > 1


def test_a_file_without_terrain_columns_is_rejected_with_a_reason(client):
    ds = upload(client, "weather_like.csv", pd.DataFrame({"wind_speed": [3.0, 4.0], "wind_from_deg": [10, 20], "station_id": ["a", "b"]}))
    rid = clean(client, ds)
    r = client.post("/api/core/sessions", json={"terrain_run": rid})
    assert r.status_code == 422 and "grid layers" in r.text
    assert client.post("/api/core/sessions", json={"terrain_run": "nope"}).status_code == 422


def test_uploaded_packets_give_a_blackout_forecast_that_respects_the_cutoff(client):
    th = pd.read_csv(RAW / "thermal_packets.csv")
    wx = pd.read_csv(RAW / "weather_packets.csv")
    th = th[th.scenario_id == "CAL01"]
    wx = wx[wx.scenario_id == "CAL01"]
    t_ds, w_ds = upload(client, "my_thermal.csv", th), upload(client, "my_weather.csv", wx)
    d = client.get("/api/blackout-custom/describe", params={"ds": t_ds, "role": "thermal"}).json()
    assert "CAL01" in d["scenarios"] and d["available_step_range"][1] > 30
    body = {"thermal_ds": t_ds, "weather_ds": w_ds, "scenario_id": "CAL01", "cutoff": 30, "ignition": [31, 31]}
    r = client.post("/api/blackout-custom/run", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["cleaning"]["thermal"]["withheld_as_future"] > 0 and out["sensors"]["rule"].endswith("<= 30")
    assert len(out["wind"]["speed"]) == 31 and out["expected"]["p_affected_now"] > 50
    # same data, same cutoff, via the built-in path: the two forecasts must agree closely
    import base64

    from fireline.api.core_routes import _q  # noqa: F401
    mine = np.frombuffer(base64.b64decode(out["layers"]["p_affected_now"]), np.uint8) / 255.0
    ref = np.frombuffer(base64.b64decode(client.get("/api/blackout/CAL01/30").json()["layers"]["p_affected_now"]), np.uint8) / 255.0
    assert np.corrcoef(mine, ref)[0, 1] > 0.9
    # poisoning: change every packet that arrives after the cutoff; the forecast must not change
    late = th.available_step > 30
    th2 = th.copy()
    th2.loc[late, "thermal_value"] = 100.0
    t2 = upload(client, "poisoned.csv", th2)
    out2 = client.post("/api/blackout-custom/run", json={**body, "thermal_ds": t2}).json()
    assert out2["layers"]["p_affected_now"] == out["layers"]["p_affected_now"]


def test_blackout_upload_validation(client):
    t_ds = upload(client, "t.csv", pd.DataFrame({"source_id": ["A"], "thermal_value": [0.5], "event_step": [1], "available_step": [2]}))
    w_ds = upload(client, "w.csv", pd.DataFrame({"wind_speed": [5.0], "wind_from_deg": [90.0], "event_step": [1], "available_step": [2]}))
    r = client.post("/api/blackout-custom/run", json={"thermal_ds": t_ds, "weather_ds": w_ds, "cutoff": 5, "ignition": [31, 31]})
    assert r.status_code == 422 and "cell_id" in r.text
    assert client.post("/api/blackout-custom/run", json={"thermal_ds": t_ds, "weather_ds": w_ds, "cutoff": 5, "ignition": [99, 3]}).status_code == 422
    assert client.get("/api/blackout-custom/describe", params={"ds": "nope", "role": "thermal"}).status_code == 422
