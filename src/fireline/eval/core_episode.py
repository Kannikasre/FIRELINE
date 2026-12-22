"""FIRELINE-mode scenarios and the episode runner on the 64x64 core engine (the fire state is observed exactly)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import yaml

from blackout.prior import base_params
from fireline.agents.core_fleet import FireView, make_fleet
from fireline.agents.units import build_units, load_types
from fireline.core.config import ROOT
from fireline.optim.core_planning import CachedEdges, Situation, Strategy
from fireline.sim.core_env import Env, load_core_env
from fireline.sim.engine import SimParams, Simulation, Wind, apply_events
from fireline.sim.engine import SimParams as _SP  # noqa: F401

Cell = tuple[int, int]
STEPS = 72
_EDGE_CACHE: dict[int, CachedEdges] = {}


def objective() -> dict[str, float]:
    return {k: float(v) for k, v in yaml.safe_load((ROOT / "config" / "objective.yaml").read_text(encoding="utf-8")).items()}


def edges_for(env: Env, params: SimParams) -> CachedEdges:
    key = id(env) * 31 + hash(tuple(sorted(params.__dict__.items())))
    if key not in _EDGE_CACHE:
        _EDGE_CACHE[key] = CachedEdges(env, params)
    return _EDGE_CACHE[key]


@dataclass
class Scenario:
    name: str
    seed: int
    ignitions: tuple[Cell, ...]
    wind: Wind
    value: np.ndarray
    composition: dict[str, int]
    depot: Cell
    shifts: tuple[tuple[int, float], ...] = ()
    max_steps: int = STEPS
    meta: dict = field(default_factory=dict)


def make_scenario(seed: int, composition: dict[str, int] | None = None, n_shifts: int | None = None, speed: tuple[float, float] = (5.0, 10.0),
                  n_ignitions: int | None = None, env: Env | None = None) -> Scenario:
    """A FIRELINE scenario on the real core terrain. Wind range and shift size follow what the dataset's own scenarios show
    (6-10 m/s, two shifts of 100-165 degrees); ignition, depot, value map and fleet are SYNTHETIC assumptions."""
    env = env or load_core_env()
    rng = np.random.default_rng(50_000 + seed)
    burnable = np.argwhere(env.burnable)
    inner = burnable[(np.abs(burnable - 32) <= 16).all(axis=1)]
    if len(inner) < 4:
        inner = burnable
    k = int(rng.integers(1, 3)) if n_ignitions is None else n_ignitions
    ign = tuple((int(r), int(c)) for r, c in inner[rng.choice(len(inner), size=k, replace=False)])
    d0 = float(rng.uniform(0, 360))
    sp0 = float(rng.uniform(*speed))
    nsh = int(rng.integers(0, 3)) if n_shifts is None else n_shifts
    ev, deg, shifts = [], d0, []
    for s in sorted(rng.choice(np.arange(10, 56), size=nsh, replace=False)) if nsh else []:
        deg = (deg + float(rng.uniform(100, 165)) * rng.choice([-1, 1])) % 360.0
        ev.append({"step": int(s), "type": "wind_shift", "deg": deg})
        shifts.append((int(s), deg))
    wind = apply_events(Wind(np.full(STEPS + 12, sp0), np.full(STEPS + 12, d0)), ev)
    ar = np.array(ign, float).mean(0)
    far = burnable[(np.hypot(burnable[:, 0] - ar[0], burnable[:, 1] - ar[1]) > 12) & (np.hypot(burnable[:, 0] - ar[0], burnable[:, 1] - ar[1]) < 24)]
    if len(far) == 0:
        far = burnable[np.argsort(-np.hypot(burnable[:, 0] - ar[0], burnable[:, 1] - ar[1]))[:50]]
    depot = tuple(int(v) for v in far[rng.integers(len(far))])
    rr, cc = np.indices(env.shape)
    value = np.where(env.burnable, 1.0, 0.0)
    for _ in range(3):
        r, c = rng.integers(8, 56, size=2)
        value = value + 5.0 * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 4.0**2)) * env.burnable
    comp = composition or load_types()[1]
    return Scenario(f"fireline-{seed:03d}", seed, ign, wind, value, comp, depot, tuple(shifts))


def situation(sim: Simulation, scn: Scenario, params: SimParams, edges: CachedEdges, t: int, seed: int) -> Situation:
    """Exact-observation situation: the planner is told the true fire state and the CURRENT wind (not the future wind)."""
    sp, dg, _ = scn.wind.at(t)
    return Situation(sim.env, t, (sp, dg), sim.burning()[0].astype(float), sim.affected()[0].astype(float), sim.blocked[0].copy(),
                     scn.value, params, edges, seed)


def run_episode(scn: Scenario, strategy: Strategy, seed: int = 0, types: dict | None = None, params: SimParams | None = None,
                keep_trace: bool = False) -> dict:
    env = load_core_env()
    params = params or base_params()
    edges = edges_for(env, params)
    types = types or load_types()[0]
    sim = Simulation(env, params, 1, seed=scn.seed * 10 + seed)       # the real fire: identical random draws for every strategy
    sim.ignite(list(scn.ignitions))
    units = build_units(scn.composition, [scn.depot], types) if strategy.uses_fleet else []
    fleet = make_fleet(env, units, scn.depot)
    strategy.reset()
    if hasattr(strategy, "seed"):
        strategy.seed = scn.seed
    view = FireView(env)
    ms: list[float] = []
    peak, trace = int(sim.burning().sum()), []
    end_t = scn.max_steps
    for t in range(scn.max_steps):
        if not sim.burning().any():
            end_t = t
            break
        view.set(sim.burning()[0], sim.affected()[0], sim.blocked[0])
        if units:
            t0 = time.perf_counter()
            sit = situation(sim, scn, params, edges, t, scn.seed)
            fleet.prepare(view)
            fleet.assign(strategy.plan(sit, fleet, view), view)
            ms.append(1000 * (time.perf_counter() - t0))
            fleet.step(view)
            m = view.take()
            if m.any():
                sim.treat(m)
        sim.step(*scn.wind.at(t))
        view.set(sim.burning()[0], sim.affected()[0], sim.blocked[0])
        fleet.check_safety(view)
        peak = max(peak, int(sim.burning().sum()))
        if keep_trace:
            trace.append({"t": t, "burning": sim.burning()[0].copy(), "affected": sim.affected()[0].copy(), "units": [(u.id, u.type.name, u.pos, u.status) for u in fleet.units]})
    aff = sim.affected()[0]
    contained = not sim.burning().any()
    alive = sum(u.steps_alive for u in units)
    out = {"scenario": scn.name, "strategy": strategy.name, "seed": seed, "burned_cells": int(aff.sum()), "burned_ha": float(aff.sum()) * env.cell_m**2 / 1e4,
           "value_burned": float((scn.value * aff).sum()), "contained": bool(contained), "containment_step": int(end_t if contained else scn.max_steps),
           "peak_active_cells": peak, "actions": fleet.actions(), "water_used": fleet.water_used(), "travel_m": fleet.travel_m(),
           "travel_per_unit_m": [u.distance_m for u in units], "n_units": len(units), "idle_fraction": 1.0 - (sum(u.busy_steps for u in units) / alive if alive else 0.0),
           "safety_violations": fleet.violations, "decision_ms_mean": float(np.mean(ms)) if ms else 0.0, "decision_ms_max": float(np.max(ms)) if ms else 0.0}
    if keep_trace:
        out["trace"], out["events"] = trace, fleet.events
    return out
