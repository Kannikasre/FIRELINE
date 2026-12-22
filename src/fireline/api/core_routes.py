"""Core-engine API: terrain, interactive simulation sessions (WebSocket), Blackout checkpoints, evaluation results."""
from __future__ import annotations

import asyncio
import base64
import json
import uuid
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from fireline.agents.units import load_types
from fireline.core.config import ROOT
from fireline.ops.session import STRATEGIES, Session
from fireline.sim.core_env import load_core_env

router = APIRouter()
SESSIONS: dict[str, Session] = {}
MAX_SESSIONS = 8
REP = ROOT / "reports"


def b64(a: np.ndarray, dtype: Any = np.float32) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


@router.get("/api/core/meta")
def core_meta(terrain_run: str | None = None) -> dict:
    env, source = load_core_env(), {"kind": "built-in core terrain (Blackout dataset)"}
    if terrain_run:
        from fireline.api.data_routes import state as data_state
        from fireline.data.ingest import IngestError
        from fireline.ops.custom_env import env_from_run
        try:
            env, info = env_from_run(data_state()[0], terrain_run)
        except IngestError as e:
            raise HTTPException(422, str(e)) from e
        source = {"kind": "your uploaded terrain", **info}
    types, fleet = load_types()
    return {"source": source, "grid": {"rows": 64, "cols": 64, "cell_m": env.cell_m, "step_minutes": 10},
            "elevation_b64": b64(env.elevation), "fuel_b64": b64(env.fuel_density), "moisture_b64": b64(env.fuel_moisture),
            "burnable_b64": b64(env.burnable, np.uint8), "cover_b64": b64(env.land_cover_code, np.uint8),
            "elev_range": [float(env.elevation.min()), float(env.elevation.max())],
            "strategies": STRATEGIES, "unit_types": {k: {"kind": t.kind, "action": t.action, "speed": t.speed, "tank": t.tank, "capacity": t.capacity,
                                                         "range": t.range, "cooldown": t.cooldown} for k, t in types.items()},
            "default_fleet": fleet, "orientation": "row increases northward; wind direction is the bearing the wind blows FROM",
            "stylised": "3D view is a stylised rendering of the 64x64 grid; elevation is exaggerated for readability"}


class SessionRequest(BaseModel):
    terrain_run: str | None = None
    seed: int = Field(1, ge=0, le=1_000_000)
    strategy: str = "S4"
    ignitions: list[list[int]] | None = None
    wind: dict[str, float] | None = None
    fleet: dict[str, int] | None = None


@router.post("/api/core/sessions", status_code=201)
async def create_session(req: SessionRequest) -> dict:
    if req.strategy not in STRATEGIES:
        raise HTTPException(422, f"unknown strategy {req.strategy}")
    if req.fleet and (sum(req.fleet.values()) > 20 or any(k not in load_types()[0] for k in req.fleet)):
        raise HTTPException(422, "fleet must use known unit types and at most 20 units")
    while len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))
    sid = uuid.uuid4().hex[:12]
    env = None
    if req.terrain_run:
        from fireline.api.data_routes import state as data_state
        from fireline.data.ingest import IngestError
        from fireline.ops.custom_env import env_from_run
        try:
            env, _ = await asyncio.to_thread(env_from_run, data_state()[0], req.terrain_run)
        except IngestError as e:
            raise HTTPException(422, str(e)) from e
    SESSIONS[sid] = await asyncio.to_thread(Session, req.seed, req.strategy, req.ignitions, req.wind, req.fleet, env)
    sess = SESSIONS[sid]
    return {"id": sid, "value_b64": b64(sess.scn.value), **sess.meta_json()}


@router.websocket("/ws/core/{sid}")
async def ws_core(ws: WebSocket, sid: str) -> None:
    s = SESSIONS.get(sid)
    await ws.accept()
    if s is None:
        await ws.close(code=4404)
        return
    state = {"playing": False, "speed": 4.0, "once": 0, "dirty": True}

    async def receiver() -> None:
        while True:
            msg = await ws.receive_text()
            try:
                m = json.loads(msg)
                cmd = m.get("cmd")
                if cmd == "play":
                    state["playing"] = True
                elif cmd == "pause":
                    state["playing"] = False
                elif cmd == "step":
                    state["once"] += int(m.get("n", 1))
                elif cmd == "speed":
                    state["speed"] = float(np.clip(m.get("value", 4), 0.5, 30))
                elif cmd == "reset":
                    await asyncio.to_thread(s.reset)
                elif cmd == "ignite":
                    s.ignite(int(m["r"]), int(m["c"]))
                elif cmd == "wind":
                    s.set_wind(float(m["speed"]), float(m["deg"]))
                elif cmd == "strategy" and m.get("value") in STRATEGIES:
                    await asyncio.to_thread(s.set_strategy, m["value"])
                elif cmd == "unit":
                    s.command_unit(int(m["id"]), int(m["r"]), int(m["c"]), m.get("kind", "attack"))
                elif cmd == "release":
                    s.release_unit(int(m["id"]))
            except (KeyError, ValueError, TypeError):
                await ws.send_text(json.dumps({"error": "bad command"}))
            state["dirty"] = True

    task = asyncio.create_task(receiver())
    try:
        while not task.done():
            if state["dirty"]:
                await ws.send_bytes(s.frame())
                state["dirty"] = False
            if (state["playing"] or state["once"] > 0) and not s.done:
                if state["once"] > 0:
                    state["once"] -= 1
                await asyncio.to_thread(s.step)
                await ws.send_bytes(s.frame())
                if s.done:
                    state["playing"] = False
                await asyncio.sleep(1.0 / state["speed"] if state["playing"] else 0)
            else:
                if s.done:
                    state["playing"] = False
                await asyncio.sleep(0.03)
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


@router.post("/api/core/benchmark")
async def benchmark(req: SessionRequest) -> dict:
    """Headless run of one strategy on the scenario of `seed` (no interactive changes), for comparing with a player's run."""
    from fireline.eval.core_episode import make_scenario, run_episode
    from fireline.eval.core_suite import make_strategy
    if req.strategy not in ("S0", "S1", "S3", "S4"):
        raise HTTPException(422, "benchmark strategy must be S0, S1, S3 or S4")

    def job() -> dict:
        r = run_episode(make_scenario(req.seed, composition=req.fleet), make_strategy(req.strategy))
        return {k: r[k] for k in ("burned_cells", "value_burned", "contained", "containment_step", "peak_active_cells", "safety_violations", "water_used", "travel_m")}
    return {"seed": req.seed, "strategy": req.strategy, **(await asyncio.to_thread(job))}


# ------------------------------------------------------------------------------------------- Blackout
SOURCES = {"CAL01": "calibration_predictions.csv", "BLIND01": "blackout_predictions.csv", "BLIND02": "blackout_predictions.csv"}


@lru_cache(maxsize=4)
def _pred(name: str) -> pd.DataFrame:
    f = ROOT / "submission" / name
    if not f.exists():
        raise HTTPException(404, f"{name} not found: run `python tasks.py blackout`")
    return pd.read_csv(f)


def _q(a: np.ndarray) -> str:
    return b64(np.clip(np.rint(a * 255), 0, 255), np.uint8)


@router.get("/api/blackout/scenarios")
def blackout_scenarios() -> dict:
    return {"scenarios": [{"id": "CAL01", "has_truth": True, "note": "held-out predictions (leave-one-checkpoint-out); truth shown only on request"},
                          {"id": "BLIND01", "has_truth": False, "note": "no truth exists: predictions and plans only"},
                          {"id": "BLIND02", "has_truth": False, "note": "no truth exists: predictions and plans only"}],
            "checkpoints": [18, 30, 42, 54, 66], "layers": ["p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]}


@router.get("/api/blackout/{scenario}/{checkpoint}")
def blackout_view(scenario: str, checkpoint: int) -> dict:
    from blackout import obs
    from blackout.evaluate import truth_frame
    from blackout.wind import detect_shifts, estimate_wind
    if scenario not in SOURCES or checkpoint not in (18, 30, 42, 54, 66):
        raise HTTPException(404, "unknown scenario or checkpoint")
    p = _pred(SOURCES[scenario])
    p = p[(p.scenario_id == scenario) & (p.cutoff_step == checkpoint)].sort_values("cell_id")
    out: dict[str, Any] = {"scenario": scenario, "checkpoint": checkpoint, "layers": {k: _q(p[k].to_numpy().reshape(64, 64))
                                                                               for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")},
                           "quantisation": "uint8 = round(255 * probability)",
                           "expected": {k: float(p[k].sum()) for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")}}
    est = estimate_wind(scenario, checkpoint)
    out["wind"] = {"speed": est.speed.tolist(), "deg": est.deg.tolist(), "deg_sd": est.deg_sd.tolist(), "shifts_detected": detect_shifts(est, 45.0)}
    d = obs.available_thermal(scenario, checkpoint)
    v = np.where(d.thermal_unit.to_numpy() == "pct", d.thermal_value.to_numpy() / 100.0, d.thermal_value.to_numpy())
    last = d.event_step.to_numpy() >= checkpoint - 2
    out["sensors"] = {"n_packets_available": len(d), "recent": [{"cell": int(cell[1:]), "v": round(float(x), 3), "src": s}
                                                                       for cell, x, s in zip(d.cell_id[last], v[last], d.source_id[last], strict=True)][:2500],
                      "rule": f"only packets with available_step <= {checkpoint}"}
    plans = REP / "evaluation" / "blind_plans.json"
    if plans.exists():
        out["plans"] = [r for r in json.loads(plans.read_text())["plans"] if r["scenario"] == scenario and r["checkpoint"] == checkpoint]
    if scenario == "CAL01":
        t = truth_frame()
        t = t[t.cutoff_step == checkpoint].sort_values("cell_id")
        out["truth"] = {"burning_b64": b64(t.burning_now.to_numpy(), np.uint8), "affected_b64": b64(t.affected_now.to_numpy(), np.uint8),
                        "note": "CAL01 only; used for display and for scoring, never as an input to the forecast shown"}
    return out


@router.get("/api/evaluation")
def evaluation() -> dict:
    out: dict[str, Any] = {}
    for key, f in (("fireline", "fireline_core.json"), ("blackout_ops", "blackout_ops.json"), ("blackout_loco", "../blackout/loco_cal01.json"),
                   ("wind_shift", "../blackout/wind_shift_study.json")):
        p = REP / "evaluation" / f
        out[key] = json.loads(p.read_text()) if p.exists() else None
    return out


class CustomBlackout(BaseModel):
    thermal_ds: str
    weather_ds: str
    scenario_id: str | None = None
    cutoff: int = Field(ge=0, le=500)
    ignition: list[int] = Field([31, 31], min_length=2, max_length=2)


@router.get("/api/blackout-custom/describe")
async def custom_describe(ds: str, role: str) -> dict:
    from blackout import custom
    from fireline.api.data_routes import state as data_state
    from fireline.data.ingest import IngestError
    if role not in ("thermal", "weather"):
        raise HTTPException(422, "role must be thermal or weather")
    try:
        return await asyncio.to_thread(custom.describe, data_state()[0], ds, role)
    except (IngestError, KeyError, ValueError) as e:
        raise HTTPException(422, str(e)) from e


@router.post("/api/blackout-custom/run")
async def custom_run(req: CustomBlackout) -> dict:
    from blackout import custom
    from fireline.api.data_routes import state as data_state
    from fireline.data.ingest import IngestError
    try:
        r = await asyncio.to_thread(custom.run_custom, data_state()[0], req.thermal_ds, req.weather_ds, req.scenario_id, req.cutoff, (req.ignition[0], req.ignition[1]))
    except (IngestError, KeyError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    r["layers"] = {k: _q(v) for k, v in r["layers"].items()}
    r["quantisation"] = "uint8 = round(255 * probability)"
    return r
