"""Scenarios and the single-episode runner shared by every strategy."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import yaml

from fireline.agents.fleet import Cell, Fleet
from fireline.agents.units import build_units, load_types
from fireline.core.config import ROOT
from fireline.data.synthetic import synthetic_environment
from fireline.optim.risk import RiskModel, UniformRisk
from fireline.optim.strategies import Context, Strategy
from fireline.sim.ca import Simulation
from fireline.sim.environment import Environment, Weather
from fireline.sim.events import Event, apply_events


def load_objective() -> dict[str, float]:
    return {k: float(v) for k, v in yaml.safe_load(
        (ROOT / "config" / "objective.yaml").read_text(encoding="utf-8")).items()}


@dataclass(frozen=True)
class Scenario:
    name: str
    env: Environment
    ignitions: tuple[Cell, ...]
    value: np.ndarray
    composition: dict[str, int]
    depot: Cell
    max_steps: int = 96


def make_synthetic_scenario(seed: int, composition: dict[str, int] | None = None,
                            max_steps: int = 96, wind: tuple[float, float] = (3.0, 8.0),
                            rh: tuple[float, float] = (18.0, 35.0), n_ignitions: int = 1,
                            events: list[Event] | None = None, wind_from: float | None = None,
                            ignitions: list[Cell] | None = None) -> Scenario:
    """SYNTHETIC scenario: synthetic terrain, random ignition, wind and value map."""
    rng = np.random.default_rng(10_000 + seed)
    weather = Weather.constant(max_steps + 12, float(rng.uniform(*wind)), float(wind_from if wind_from is not None else rng.uniform(0, 360)),
                               30.0, float(rng.uniform(*rh)))
    if events:
        weather = apply_events(weather, events)
    env = synthetic_environment(seed, steps=max_steps + 12, weather=weather)
    burnable = np.argwhere(env.fuel > 0)
    centre = burnable[(np.abs(burnable - 32) <= 12).all(axis=1)]
    picks = centre[rng.choice(len(centre), size=n_ignitions, replace=False)]
    ign_all = tuple((int(r), int(c)) for r, c in picks)
    if ignitions:
        ign_all = tuple((int(r), int(c)) for r, c in ignitions)
    ign = ign_all[0]
    far = burnable[np.hypot(burnable[:, 0] - ign[0], burnable[:, 1] - ign[1]) > 10]
    far = far[np.hypot(far[:, 0] - ign[0], far[:, 1] - ign[1]) < 20]
    if len(far) == 0:  # ignition near an edge: fall back to the burnable cells farthest from it
        dist = np.hypot(burnable[:, 0] - ign[0], burnable[:, 1] - ign[1])
        far = burnable[np.argsort(-dist)[:50]]
    depot = tuple(int(v) for v in far[rng.integers(len(far))])
    rr, cc = np.indices(env.shape)
    value = np.ones(env.shape)
    for _ in range(3):
        r, c = rng.integers(8, 56, size=2)
        value += 5.0 * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 4.0**2))
    comp = composition or load_types()[1]
    return Scenario(f"synthetic-{seed}", env, ign_all, value, comp, depot, max_steps)


def run_episode(scn: Scenario, strategy: Strategy, seed: int = 0, risk: RiskModel | None = None,
                weights: dict[str, float] | None = None, keep_trace: bool = False,
                types: dict | None = None) -> dict:
    types = types or load_types()[0]
    sim = Simulation(scn.env, list(scn.ignitions), seed=seed)
    units = build_units(scn.composition, [scn.depot], types) if strategy.uses_fleet else []
    fleet = Fleet(scn.env, units, scn.depot)
    ctx = Context(scn.value, risk or UniformRisk(), weights or load_objective(), seed)
    strategy.reset()
    decision_ms: list[float] = []
    peak = sim.active_cells()
    trace: list[dict] = []
    contained_at: float | None = None
    for k in range(scn.max_steps):
        if sim.contained():
            contained_at = sim.time_min
            break
        if units:
            t0 = time.perf_counter()
            fleet.prepare(sim)
            plan = strategy.plan(sim, fleet, ctx, k)
            fleet.assign(plan, sim)
            decision_ms.append(1000 * (time.perf_counter() - t0))
            fleet.step(sim)
        sim.step()
        fleet.check_safety(sim)
        peak = max(peak, sim.active_cells())
        if keep_trace:
            trace.append({
                "t": sim.time_min, "state": sim.state.copy(),
                "units": [
                    (u.id, u.type.name, u.pos, u.status, u.tank, u.cooldown_left,
                     None if u.assignment is None else {
                         "kind": u.assignment.kind, "cell": u.assignment.cell,
                         "reason": u.assignment.reason, "eta": u.assignment.eta_steps,
                         "alternatives": list(u.assignment.alternatives)})
                    for u in fleet.units],
                "burned": sim.burned_cells(), "active": sim.active_cells(),
                "water": fleet.water_used(), "travel_m": fleet.travel_m()})
    if contained_at is None and sim.contained():
        contained_at = sim.time_min
    horizon_min = scn.max_steps * sim.dt
    alive_steps = sum(u.steps_alive for u in units)
    out = {
        "scenario": scn.name, "strategy": strategy.name, "seed": seed,
        "synthetic": scn.env.is_synthetic,
        "burned_ha": sim.burned_area_ha(),
        "contained": contained_at is not None,
        "containment_min": contained_at if contained_at is not None else horizon_min,
        "peak_active_cells": peak,
        "water_used": fleet.water_used(),
        "actions": fleet.actions(),
        "travel_m": fleet.travel_m(),
        "travel_per_unit_m": [u.distance_m for u in units],
        "n_units": len(units),
        "utilisation": (sum(u.busy_steps for u in units) / alive_steps) if alive_steps else 0.0,
        "safety_violations": fleet.violations,
        "value_burned": float(scn.value[sim.ignition_time >= 0].sum()),
        "decision_ms_mean": float(np.mean(decision_ms)) if decision_ms else 0.0,
        "decision_ms_max": float(np.max(decision_ms)) if decision_ms else 0.0,
    }
    if keep_trace:
        out["trace"] = trace
        out["events"] = fleet.events
    return out
