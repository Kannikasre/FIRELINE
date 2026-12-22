"""Typed HTTP API for the Fireline decision-support UI. Everything is computed locally."""
from __future__ import annotations

import base64
import dataclasses
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fireline.agents.units import load_types
from fireline.core.config import ROOT, load_sim_constants
from fireline.eval.episode import Scenario, load_objective, make_synthetic_scenario, run_episode
from fireline.eval.suite import STRATEGY_KEYS, make_strategy, scripted_events
from fireline.sim.ca import Simulation
from fireline.sim.spread import terrain_gradient

WEB_DIST = ROOT / "web" / "dist"
REPORTS = ROOT / "reports"
DOWNLOADS = {"results.json": REPORTS / "results.json", "results.csv": REPORTS / "results.csv",
             "EVALUATION.md": REPORTS / "EVALUATION.md", "summary.png": REPORTS / "summary.png",
             "MANIFEST.json": ROOT / "data" / "MANIFEST.json"}
EventName = Literal["wind_shift", "wind_ramp", "moisture_drop", "gust"]


class ScenarioParams(BaseModel):
    seed: int = Field(1, ge=0, le=1_000_000)
    wind_speed: float = Field(8.0, ge=0, le=30, description="10 m wind speed, m/s")
    wind_from: float | None = Field(None, ge=0, lt=360, description="Bearing the wind blows from, degrees")
    rh: float = Field(20.0, ge=5, le=100, description="Relative humidity, percent")
    n_ignitions: int = Field(2, ge=1, le=5)
    ignitions: list[tuple[int, int]] | None = None
    fleet: dict[str, int] | None = None
    events: list[EventName] = []
    max_steps: int = Field(96, ge=12, le=144)


class RunRequest(BaseModel):
    scenario: ScenarioParams = ScenarioParams()
    strategies: list[str] = ["S1", "S3p"]
    seed: int = Field(0, ge=0, le=1_000_000)


def b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def build_scenario(p: ScenarioParams) -> Scenario:
    types, default = load_types()
    fleet = p.fleet if p.fleet is not None else default
    bad = [k for k in fleet if k not in types]
    if bad or any(v < 0 or v > 12 for v in fleet.values()) or sum(fleet.values()) < 1:
        raise HTTPException(422, f"invalid fleet {fleet}; types are {sorted(types)}, 1 to 12 per type")
    kw: dict[str, Any] = dict(composition=fleet, max_steps=p.max_steps,
                              wind=(p.wind_speed, p.wind_speed), rh=(p.rh, p.rh),
                              n_ignitions=p.n_ignitions, wind_from=p.wind_from, ignitions=p.ignitions)
    h0, w0 = load_sim_constants().rows, load_sim_constants().cols
    for r, c in p.ignitions or []:
        if not (0 <= r < h0 and 0 <= c < w0):
            raise HTTPException(422, f"ignition ({r},{c}) is outside the {h0}x{w0} grid")
    base = make_synthetic_scenario(p.seed, **kw)
    ws, wd, *_ = base.env.weather.at(0)
    scn = make_synthetic_scenario(p.seed, **kw, events=[e for n in p.events for e in scripted_events(n, wd, ws)])
    h, w = scn.env.shape
    for r, c in scn.ignitions:
        if not (0 <= r < h and 0 <= c < w) or scn.env.fuel[r, c] == 0:
            raise HTTPException(422, f"ignition ({r},{c}) is outside the grid or on non-fuel")
    return scn


def scenario_payload(scn: Scenario, p: ScenarioParams) -> dict[str, Any]:
    env = scn.env
    gx, gy = terrain_gradient(env.elevation, env.cell_size_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.degrees(np.arctan2(-gx, -gy)) % 360.0
    sim = Simulation(env, list(scn.ignitions))
    wx = env.weather
    n = scn.max_steps
    k = load_sim_constants()
    return {
        "synthetic": env.is_synthetic, "label": env.label, "name": scn.name,
        "shape": list(env.shape), "cell_size_m": k.cell_size_m, "step_minutes": k.step_minutes,
        "max_steps": n,
        "elevation_b64": b64(env.elevation, "<f4"), "fuel_b64": b64(env.fuel, "u1"),
        "value_b64": b64(scn.value, "<f4"), "slope_b64": b64(slope, "<f4"),
        "aspect_b64": b64(aspect, "<f4"), "moisture_b64": b64(sim.moisture, "<f4"),
        "ignitions": [list(c) for c in scn.ignitions], "depot": list(scn.depot),
        "composition": scn.composition,
        "weather": {"wind_speed": wx.wind_speed[:n].round(2).tolist(),
                    "wind_from": wx.wind_from[:n].round(1).tolist(),
                    "temp_c": wx.temp_c[:n].round(1).tolist(), "rh": wx.rh[:n].round(1).tolist()},
        "events": p.events,
    }


# --------------------------------------------------------------------------- run jobs
_pool = ThreadPoolExecutor(max_workers=2)
_jobs: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def _run_one(scn: Scenario, key: str, seed: int) -> dict[str, Any]:
    strat, risk = make_strategy(key, seed)
    r = run_episode(scn, strat, seed=seed, risk=risk, keep_trace=True)
    sim0 = Simulation(scn.env, list(scn.ignitions), seed=seed)
    frames = [sim0.state] + [t["state"] for t in r["trace"]]
    units = [[
        {"id": u[0], "type": u[1], "r": u[2][0], "c": u[2][1], "status": u[3], "tank": u[4],
         "cooldown": u[5], "assignment": None if u[6] is None else {
             **u[6], "cell": None if u[6]["cell"] is None else list(u[6]["cell"])}}
        for u in t["units"]] for t in r["trace"]]
    units.insert(0, [{**x, "status": "idle"} for x in units[0]] if units else [])
    kpi_keys = ("burned_ha", "contained", "containment_min", "peak_active_cells", "water_used", "actions",
                "travel_m", "utilisation", "safety_violations", "value_burned", "decision_ms_mean")
    return {
        "key": key, "label": STRATEGY_KEYS[key], "frames": len(frames),
        "frames_b64": b64(np.stack(frames), "u1"), "units": units,
        "series": {"burned": [int((sim0.ignition_time >= 0).sum())] + [t["burned"] for t in r["trace"]],
                   "active": [sim0.active_cells()] + [t["active"] for t in r["trace"]],
                   "water": [0] + [t["water"] for t in r["trace"]],
                   "travel_m": [0.0] + [t["travel_m"] for t in r["trace"]]},
        "act_steps": sorted({e["step"] + 1 for e in r["events"] if e["type"] == "act"}),
        "lost_steps": sorted({e["step"] + 1 for e in r["events"] if e["type"] == "suspended"}),
        "kpis": {k: r[k] for k in kpi_keys},
    }


def _job(job_id: str, req: RunRequest, scn: Scenario) -> None:
    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        out = {k: _run_one(scn, k, req.seed) for k in req.strategies}
        with _lock:
            _jobs[job_id].update(status="done", result=out)
    except Exception as e:  # reported to the client, never swallowed
        with _lock:
            _jobs[job_id].update(status="error", error=f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- app
app = FastAPI(title="Fireline API", version="0.1.0",
              description="Wildfire simulation and containment decision support. Local only.")
from fireline.api.data_routes import router as data_router

app.include_router(data_router)
from fireline.api.core_routes import router as core_router

app.include_router(core_router)


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    k = load_sim_constants()
    types, default = load_types()
    return {"constants": {"rows": k.rows, "cols": k.cols, "cell_size_m": k.cell_size_m,
                          "step_minutes": k.step_minutes},
            "data_mode": "SYNTHETIC", "strategies": STRATEGY_KEYS, "unit_types": sorted(types),
            "default_fleet": default, "objective": load_objective(),
            "unit_specs": {n: dataclasses.asdict(t) for n, t in types.items()},
            "has_results": (REPORTS / "results.json").exists(),
            "has_model": (REPORTS / "models" / "tabular_metrics.json").exists() or (REPORTS / "models" / "image_metrics.json").exists(),
            "has_data_quality": (REPORTS / "data_quality.json").exists()}


@app.post("/api/scenario")
def scenario(p: ScenarioParams = ScenarioParams()) -> dict[str, Any]:
    return scenario_payload(build_scenario(p), p)


@app.post("/api/run", status_code=202)
def start_run(req: RunRequest) -> dict[str, str]:
    bad = [k for k in req.strategies if k not in STRATEGY_KEYS]
    if bad or not req.strategies:
        raise HTTPException(422, f"unknown strategies {bad}; choose from {sorted(STRATEGY_KEYS)}")
    scn = build_scenario(req.scenario)
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"status": "queued"}
    _pool.submit(_job, job_id, req, scn)
    return {"job_id": job_id}


@app.get("/api/run/{job_id}")
def get_run(job_id: str) -> dict[str, Any]:
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


@lru_cache(maxsize=16)
def _forecast(params_json: str, k: int) -> dict[str, Any]:
    p = ScenarioParams.model_validate_json(params_json)
    scn = build_scenario(p)
    n = scn.max_steps
    ign = np.full((k, *scn.env.shape), np.inf)
    for i in range(k):
        s = Simulation(scn.env, list(scn.ignitions), seed=50_000 + i)
        s.run(n, stop_when_contained=False)
        ign[i] = np.where(s.ignition_time >= 0, s.ignition_time, np.inf)
    horizons = {"1h": 60, "3h": 180, "6h": 360, "end": n * 10}
    prob = {h: (ign <= m).mean(axis=0) for h, m in horizons.items()}
    burned = np.isfinite(ign)
    with np.errstate(all="ignore"):
        q = {name: np.where(burned.mean(axis=0) >= 0.5, np.nanpercentile(np.where(burned, ign, np.nan), pct, axis=0), -1.0)
             for name, pct in (("p10", 10), ("p50", 50), ("p90", 90))}
    score = prob["end"] * scn.value
    regions = []
    for br in range(8):
        for bc in range(8):
            blk = (slice(br * 8, br * 8 + 8), slice(bc * 8, bc * 8 + 8))
            regions.append({"block": [br, bc], "centre": [br * 8 + 4, bc * 8 + 4],
                            "mean_burn_probability": float(prob["end"][blk].mean()),
                            "value": float(scn.value[blk].sum()), "score": float(score[blk].sum())})
    regions.sort(key=lambda r: -r["score"])
    return {"synthetic": True, "method": "ensemble of no-response physics simulations (no learned model)",
            "rollouts": k, "horizon_min": n * 10,
            "burn_prob_b64": {h: b64(v, "<f4") for h, v in prob.items()},
            "arrival_min_b64": {n_: b64(v, "<f4") for n_, v in q.items()},
            "regions": regions[:10]}


@app.post("/api/forecast")
def forecast(p: ScenarioParams = ScenarioParams(), rollouts: int = 30) -> dict[str, Any]:
    if not 5 <= rollouts <= 100:
        raise HTTPException(422, "rollouts must be 5 to 100")
    build_scenario(p)
    return _forecast(p.model_dump_json(), rollouts)


def _json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/api/results")
def results() -> Any:
    r = _json_file(REPORTS / "results.json")
    if r is None:
        raise HTTPException(404, "reports/results.json not found; run scripts/run_evaluation.py")
    return r


@app.get("/api/episodes")
def episodes() -> list[dict[str, Any]]:
    raw = _json_file(REPORTS / "episodes_raw.json")
    if raw is None:
        raise HTTPException(404, "reports/episodes_raw.json not found")
    return [{"seed": r["scn_seed"], "key": r["key"], "burned_ha": r["burned_ha"],
             "containment_min": r["containment_min"]} for r in raw if r["group"] == "main"]


@app.get("/api/dataset")
def dataset() -> dict[str, Any]:
    manifest = _json_file(ROOT / "data" / "MANIFEST.json") or {"files": []}
    issues = (ROOT / "docs" / "DATA_ISSUES.md")
    rows = [ln.strip("| ").split(" | ") for ln in issues.read_text(encoding="utf-8").splitlines()
            if ln.startswith("|") and not ln.startswith("|---") and not ln.startswith("| Date")] if issues.exists() else []
    return {"files": manifest["files"], "issues": rows, "quality_report": _json_file(REPORTS / "data_quality.json"),
            "image_quality": _json_file(REPORTS / "image_quality.json")}


@app.get("/api/model")
def model() -> dict[str, Any]:
    tab = _json_file(REPORTS / "models" / "tabular_metrics.json")
    img = _json_file(REPORTS / "models" / "image_metrics.json")
    return {"available": tab is not None or img is not None, "tabular": tab, "image": img,
            "reason": None if (tab or img) else "No model has been trained: reports/models/*.json do not exist."}


@app.get("/api/files/{name}")
def download(name: str) -> FileResponse:
    if name not in DOWNLOADS or not DOWNLOADS[name].exists():
        raise HTTPException(404, "file not available")
    return FileResponse(DOWNLOADS[name], filename=name)


if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        target = (WEB_DIST / path).resolve()
        if path and target.is_file() and WEB_DIST in target.parents:
            return FileResponse(target)
        return FileResponse(WEB_DIST / "index.html")
