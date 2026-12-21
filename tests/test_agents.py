"""Fleet constraints, safety rules, plan validity and fairness (synthetic scenarios only)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from fireline.agents.fleet import Fleet
from fireline.agents.units import build_units, load_types
from fireline.eval.episode import Scenario, make_synthetic_scenario, run_episode
from fireline.optim.strategies import (
    Context, GreedyNearest, NoResponse, PredictiveContainment, StaticRandom, ThreatHungarian,
)
from fireline.sim.ca import BURNING, Simulation

TYPES, DEFAULT = load_types()
HARD = dict(composition={"crew": 2, "engine": 1, "dozer": 1, "helicopter": 1},
            wind=(7, 12), rh=(10, 20), n_ignitions=3)


def _unit_types(scn: Scenario) -> dict[int, object]:
    return {u.id: u.type for u in build_units(scn.composition, [scn.depot], TYPES)}


def _run(strategy, seed: int = 1, hard: bool = False):
    scn = make_synthetic_scenario(seed, **(HARD if hard else {}))
    return scn, run_episode(scn, strategy, seed=0, keep_trace=True)


def test_capacity_cooldown_speed_and_tank_constraints() -> None:
    for strategy in (GreedyNearest(), ThreatHungarian()):
        scn, r = _run(strategy, seed=1)
        types = _unit_types(scn)
        last_act: dict[int, int] = {}
        for ev in r["events"]:
            t = types[ev["unit"]]
            if ev["type"] == "act":
                assert len(ev["cells"]) <= t.capacity
                assert ev["tank"] >= 0
                if ev["unit"] in last_act:
                    assert ev["step"] - last_act[ev["unit"]] >= t.cooldown + 1
                last_act[ev["unit"]] = ev["step"]
            if ev["type"] == "move":
                assert ev["budget_used"] <= t.speed + 1e-9


def test_refills_happen_at_depot() -> None:
    scn, r = _run(GreedyNearest(), seed=1)
    refills = [e for e in r["events"] if e["type"] == "refill_start"]
    assert refills, "scenario should exhaust at least one tank"
    assert all(tuple(e["pos"]) == scn.depot for e in refills)


def test_units_keep_buffer_and_avoid_water() -> None:
    scn, r = _run(ThreatHungarian(), seed=1, hard=True)
    types = _unit_types(scn)
    sim0 = Simulation(scn.env, list(scn.ignitions), seed=0)
    states = [sim0.state] + [tr["state"] for tr in r["trace"]]
    for ev in r["events"]:
        if ev["type"] != "move":
            continue
        t = types[ev["unit"]]
        burning = states[ev["step"]] == BURNING
        zone = binary_dilation(burning, iterations=t.buffer) if t.buffer else burning
        cell = tuple(ev["to"])
        assert not zone[cell], (ev, t.name)
        if t.kind != "air":
            assert scn.env.fuel[cell] != 0


def test_unit_on_burning_cell_is_suspended_and_counted() -> None:
    scn = make_synthetic_scenario(3)
    sim = Simulation(scn.env, list(scn.ignitions), seed=0)
    units = build_units({"crew": 1}, [scn.ignitions[0]], TYPES)
    fleet = Fleet(scn.env, units, scn.depot)
    assert fleet.check_safety(sim) == 1
    assert units[0].suspended and fleet.violations == 1
    assert fleet.check_safety(sim) == 0


def test_plans_have_unique_targets_and_explanations() -> None:
    scn = make_synthetic_scenario(2, **HARD)
    sim = Simulation(scn.env, list(scn.ignitions), seed=0)
    for k in range(4):
        sim.step()
    fleet = Fleet(scn.env, build_units(scn.composition, [scn.depot], TYPES), scn.depot)
    fleet.prepare(sim)
    ctx = Context(scn.value)
    for strategy in (ThreatHungarian(), PredictiveContainment()):
        plan = strategy.plan(sim, fleet, ctx, 4)
        assert plan
        attack = [a.cell for a in plan.values() if a.kind == "attack"]
        assert len(attack) == len(set(attack))
        breaks = [c for a in plan.values() if a.kind == "break" for c in a.cells]
        assert len(breaks) == len(set(breaks))
        assert all(a.reason for a in plan.values())
        assert all(a.eta_steps >= 0 and np.isfinite(a.eta_steps) for a in plan.values())


def test_s2_is_reproducible() -> None:
    scn = make_synthetic_scenario(1)
    a = run_episode(scn, StaticRandom(seed=3), seed=0)
    b = run_episode(scn, StaticRandom(seed=3), seed=0)
    assert a["burned_ha"] == b["burned_ha"] and a["travel_m"] == b["travel_m"]


# ----------------------------------------------------------------- fairness (constraint C5)
def test_same_initial_conditions_and_random_stream() -> None:
    scn = make_synthetic_scenario(1)
    snapshot = (scn.env.elevation.copy(), scn.env.fuel.copy(), scn.env.weather.wind_speed.copy())
    runs = {s.name: run_episode(scn, s, seed=7, keep_trace=True)
            for s in (NoResponse(), GreedyNearest(), ThreatHungarian())}
    assert np.array_equal(snapshot[0], scn.env.elevation)
    assert np.array_equal(snapshot[1], scn.env.fuel)
    assert np.array_equal(snapshot[2], scn.env.weather.wind_speed)
    # until a strategy first suppresses a cell, its fire is identical to the no-response fire
    s0 = runs["S0_no_response"]["trace"]
    for name in ("S1_greedy_nearest", "S3_threat_hungarian"):
        first = min(e["step"] for e in runs[name]["events"] if e["type"] == "act")
        assert first >= 1
        for k in range(first):
            assert np.array_equal(runs[name]["trace"][k]["state"], s0[k]["state"])


def test_random_stream_unaffected_by_suppression() -> None:
    scn = make_synthetic_scenario(2)
    a = Simulation(scn.env, list(scn.ignitions), seed=11)
    b = Simulation(scn.env, list(scn.ignitions), seed=11)
    mask = np.zeros(scn.env.shape, dtype=bool)
    mask[30:34, :] = True
    b.suppress(mask)
    for _ in range(20):
        a.step()
        b.step()
    assert a.rng.bit_generator.state == b.rng.bit_generator.state


def test_s4_decision_time_budget() -> None:
    scn, r = _run(PredictiveContainment(), seed=2, hard=True)
    assert r["decision_ms_max"] < 2000.0
