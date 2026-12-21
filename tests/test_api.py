"""API contract tests (synthetic scenarios)."""
from __future__ import annotations

import base64
import time

import numpy as np
from fastapi.testclient import TestClient

from fireline.api.app import app

client = TestClient(app)


def _arr(s: str, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=dtype).reshape(shape)


def test_meta_reports_constants_and_synthetic_mode() -> None:
    m = client.get("/api/meta").json()
    assert m["constants"] == {"rows": 64, "cols": 64, "cell_size_m": 100.0, "step_minutes": 10}
    assert m["data_mode"] == "SYNTHETIC"
    assert "S4p" in m["strategies"]


def test_scenario_layers_have_grid_shape() -> None:
    s = client.post("/api/scenario", json={"seed": 3}).json()
    assert s["synthetic"] is True and s["shape"] == [64, 64]
    assert _arr(s["elevation_b64"], "<f4", (64, 64)).min() >= 1900
    fuel = _arr(s["fuel_b64"], "u1", (64, 64))
    assert set(np.unique(fuel)) <= {0, 1, 2, 3, 4}
    assert len(s["weather"]["wind_speed"]) == s["max_steps"]


def test_scenario_overrides_and_validation() -> None:
    s = client.post("/api/scenario", json={"seed": 3, "wind_speed": 9, "wind_from": 90}).json()
    assert s["weather"]["wind_speed"][0] == 9.0 and s["weather"]["wind_from"][0] == 90.0
    fuel = _arr(s["fuel_b64"], "u1", (64, 64))
    r, c = map(int, np.argwhere(fuel == 0)[0])
    assert client.post("/api/scenario", json={"seed": 3, "ignitions": [[r, c]]}).status_code == 422
    assert client.post("/api/scenario", json={"seed": 3, "ignitions": [[99, 1]]}).status_code == 422
    assert client.post("/api/scenario", json={"fleet": {"tank": 2}}).status_code == 422
    assert client.post("/api/scenario", json={"wind_speed": -1}).status_code == 422


def test_run_job_returns_frames_and_kpis() -> None:
    job = client.post("/api/run", json={"scenario": {"seed": 3, "max_steps": 24}, "strategies": ["S0", "S1"]})
    assert job.status_code == 202
    jid = job.json()["job_id"]
    for _ in range(120):
        res = client.get(f"/api/run/{jid}").json()
        if res["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert res["status"] == "done", res
    for key, out in res["result"].items():
        frames = _arr(out["frames_b64"], "u1", (out["frames"], 64, 64))
        assert frames.shape[0] == len(out["units"]) == len(out["series"]["burned"])
        assert np.all(np.diff(out["series"]["burned"]) >= 0)
    assert res["result"]["S0"]["kpis"]["water_used"] == 0
    assert client.post("/api/run", json={"strategies": ["nope"]}).status_code == 422
    assert client.get("/api/run/unknown").status_code == 404


def test_forecast_probabilities_are_valid() -> None:
    f = client.post("/api/forecast?rollouts=8", json={"seed": 3, "max_steps": 24}).json()
    p1 = _arr(f["burn_prob_b64"]["1h"], "<f4", (64, 64))
    pend = _arr(f["burn_prob_b64"]["end"], "<f4", (64, 64))
    assert 0 <= p1.min() and pend.max() <= 1 and np.all(pend >= p1)
    assert len(f["regions"]) == 10 and f["regions"][0]["score"] >= f["regions"][-1]["score"]
    assert client.post("/api/forecast?rollouts=1", json={}).status_code == 422


def test_model_and_dataset_endpoints_report_files_or_absence() -> None:
    m = client.get("/api/model").json()
    if m["available"]:
        assert m["tabular"] or m["image"]
        for k in ("A_vulnerability", "B_ignition_occurrence"):
            if m["tabular"]:
                assert 0.0 <= m["tabular"][k]["model"]["roc_auc"] <= 1.0
    else:
        assert m["tabular"] is None and m["image"] is None and m["reason"]
    d = client.get("/api/dataset").json()
    assert "quality_report" in d and "image_quality" in d
    assert all("sha256" in f for f in d["files"])


def test_results_and_downloads() -> None:
    r = client.get("/api/results")
    assert r.status_code == 200 and r.json()["label"].startswith("SYNTHETIC")
    assert client.get("/api/files/results.csv").status_code == 200
    for u in ("/api/files/../../etc/passwd", "/api/files/..%2f..%2fetc%2fpasswd"):
        r = client.get(u)
        # either rejected, or (when web/dist exists) the SPA shell; never file content
        assert r.status_code in (404, 422) or "<html" in r.text.lower()
        assert "root:" not in r.text
    assert client.get("/api/files/secret.txt").status_code == 404
