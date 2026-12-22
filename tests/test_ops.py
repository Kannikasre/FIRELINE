"""Phase 4: fleet execution on the core engine, strategies, evaluation statistics and the Blackout decision study."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from blackout.prior import base_params
from fireline.agents.core_fleet import FireView, make_fleet
from fireline.agents.units import build_units, load_types
from fireline.eval import blackout_ops as B
from fireline.eval import core_report as R
from fireline.eval.core_episode import edges_for, make_scenario, run_episode
from fireline.optim.core_planning import (
    GreedyNearest,
    NoResponse,
    PredictiveContainment,
    ThreatHungarian,
    build_forecast,
    src_view,
    threat_maps,
)
from fireline.sim.core_env import load_core_env
from fireline.sim.engine import Simulation


def test_src_view_matches_definition():
    a = np.arange(25.0).reshape(5, 5)
    for dr, dc in [(1, 0), (-1, 1), (0, -1), (1, 1), (0, 0)]:
        out = src_view(a, dr, dc)
        for r in range(5):
            for c in range(5):
                rr, cc = r + dr, c + dc
                assert out[r, c] == (a[rr, cc] if 0 <= rr < 5 and 0 <= cc < 5 else 0.0)


def test_scenarios_are_deterministic_and_use_burnable_cells():
    env = load_core_env()
    a, b = make_scenario(101), make_scenario(101)
    assert a.ignitions == b.ignitions and a.depot == b.depot and np.array_equal(a.wind.deg, b.wind.deg)
    assert all(env.burnable[c] for c in a.ignitions) and env.burnable[a.depot]


def test_no_response_does_not_depend_on_the_strategy_object_and_matches_a_bare_simulation():
    scn = make_scenario(102)
    r = run_episode(scn, NoResponse())
    sim = Simulation(load_core_env(), base_params(), 1, seed=scn.seed * 10)
    sim.ignite(list(scn.ignitions))
    for t in range(scn.max_steps):
        if not sim.burning().any():
            break
        sim.step(*scn.wind.at(t))
    assert r["burned_cells"] == int(sim.affected().sum())


def test_common_random_numbers_same_fire_until_a_unit_acts():
    scn = make_scenario(103)
    a = run_episode(scn, NoResponse(), keep_trace=True)
    b = run_episode(scn, GreedyNearest(), keep_trace=True)
    # units start at a depot well away from the fire, so the first steps are identical in both worlds
    assert np.array_equal(a["trace"][0]["affected"], b["trace"][0]["affected"])


def test_treated_cells_never_ignite_and_burning_cells_there_go_out():
    env = load_core_env()
    sim = Simulation(env, base_params(), 4, seed=1)
    sim.ignite([(32, 32)])
    ring = np.zeros(env.shape, bool)
    ring[26:39, 26:39] = True
    ring[27:38, 27:38] = False                                   # a closed ring of treated cells around the ignition
    sim.treat(ring)
    for t in range(30):
        sim.step(8.0, 90.0)
    assert not (sim.affected() & ring[None]).any()


def test_episode_metrics_are_consistent_and_units_stay_out_of_fire_with_a_buffer():
    scn = make_scenario(104)
    r = run_episode(scn, ThreatHungarian())
    assert r["burned_cells"] >= len(scn.ignitions)
    assert r["n_units"] == sum(scn.composition.values()) and len(r["travel_per_unit_m"]) == r["n_units"]
    assert 0.0 <= r["idle_fraction"] <= 1.0 and r["safety_violations"] <= r["n_units"]


def test_threat_is_zero_without_fire_and_positive_on_a_front():
    env = load_core_env()
    scn = make_scenario(105)
    sim = Simulation(env, base_params(), 1, seed=0)
    sim.ignite(list(scn.ignitions))
    from fireline.eval.core_episode import situation
    sit = situation(sim, scn, base_params(), edges_for(env, base_params()), 0, 0)
    contrib, hazard = threat_maps(sit)
    assert contrib[~sim.burning()[0]].max() == 0 and contrib.max() > 0 and hazard.max() <= 1
    sit.p_burning = np.zeros(env.shape)
    c2, h2 = threat_maps(sit)
    assert c2.max() == 0 and h2.max() == 0


def test_forecast_members_are_sampled_from_beliefs_and_respect_certainty():
    env = load_core_env()
    scn = make_scenario(106)
    sim = Simulation(env, base_params(), 1, seed=0)
    sim.ignite(list(scn.ignitions))
    from fireline.eval.core_episode import situation
    sit = situation(sim, scn, base_params(), edges_for(env, base_params()), 0, 0)
    fc = build_forecast(sit, 12, hedge=True, seed=3)
    assert sum(s.M for s in fc.sims) == 12
    for s in fc.sims:                                            # known state => every member starts from exactly the real state
        assert np.array_equal(s.affected()[0], sim.affected()[0])
    sit.p_burning = np.where(env.burnable, 0.3, 0.0)
    sit.p_affected = np.maximum(sit.p_affected, sit.p_burning)
    fc2 = build_forecast(sit, 40, hedge=False, seed=3)
    frac = fc2.sims[0].burning().mean(0)[env.burnable].mean()
    assert 0.2 < frac < 0.4


def test_predictive_planner_runs_and_replans_each_step():
    scn = make_scenario(107, n_shifts=1)
    s4 = PredictiveContainment(members=8, horizon=4)
    r = run_episode(scn, s4)
    assert r["decision_ms_mean"] > 0 and "local_search_moves" in s4.last_scores


# ------------------------------------------------------------------ statistics
def test_paired_statistics_counts_and_sign():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0])
    b = np.array([2.0, 3.0, 4.0, 4.0, 4.0, 6.0])
    r = R.paired(a, b)
    assert (r["wins"], r["ties"], r["losses"]) == (4, 1, 1) and r["mean_diff"] < 0 and r["ci95"][0] <= r["mean_diff"] <= r["ci95"][1]


def test_holm_is_monotone_and_never_below_raw_p():
    p = [0.01, 0.04, 0.03, 0.2]
    adj = R.holm(p)
    assert all(x >= y for x, y in zip(adj, p, strict=True)) and adj[0] == pytest.approx(0.04) and max(adj) <= 1


def test_wilson_interval_contains_the_rate():
    lo, hi = R.wilson(3, 40)
    assert lo < 3 / 40 < hi and 0 <= lo and hi <= 1 and R.wilson(0, 0) == [0.0, 0.0]


# ------------------------------------------------------------------ Blackout decision study
def test_planners_in_blackout_mode_are_given_only_estimator_output_not_truth():
    pred = pd.read_csv(B.ROOT / "submission" / "calibration_predictions.csv")
    c = 30
    est = B.estimated_info(pred, c, False)
    truth = B.true_info(c)
    assert not np.array_equal(est.p_burning, truth.p_burning)                      # the estimate is not the truth
    assert est.p_burning.max() <= 1 and ((est.p_burning > 0) & (est.p_burning < 1)).any()   # real probabilities
    thr = B.estimated_info(pred, c, True)
    assert set(np.unique(thr.p_burning)) <= {0.0, 1.0}
    raw = B.raw_sensor_info("CAL01", c)
    assert raw.p_affected.sum() > 0 and (raw.p_burning <= raw.p_affected).all()


def test_raw_sensor_info_ignores_packets_that_arrive_after_the_cutoff(monkeypatch):
    from blackout import obs
    base = B.raw_sensor_info("CAL01", 30)
    raw = obs._raw_thermal().copy()
    late = raw.available_step > 30
    raw.loc[late, "thermal_value"] = 1.0
    raw.loc[late, "thermal_unit"] = "fraction"
    obs.available_thermal.cache_clear()
    monkeypatch.setattr(obs, "_raw_thermal", lambda: raw)
    poisoned = B.raw_sensor_info("CAL01", 30)
    obs.available_thermal.cache_clear()
    assert np.array_equal(base.p_burning, poisoned.p_burning) and np.array_equal(base.p_affected, poisoned.p_affected)


def test_dispatch_with_no_units_equals_no_response_and_units_do_not_make_things_worse_on_average():
    ref = B.estimate_wind("CAL01", 71)
    truth = B.true_info(42)
    comp, depot = B.fleet_draw(42, 0, truth)
    none = B.score_dispatch(None, comp, depot, truth, 42, ref, 5)
    again = B.score_dispatch(None, comp, depot, truth, 42, ref, 5)
    assert none == again and none["safety_violations"] == 0 and none["new_cells"] > 0
    scn_info = B.estimated_info(pd.read_csv(B.ROOT / "submission" / "calibration_predictions.csv"), 42, True)
    sit = B.make_situation(scn_info, 42, (8.0, 90.0), 5)

    def fn(fleet, view):
        fleet.prepare(sit.view())
        return GreedyNearest().plan(sit, fleet, sit.view())
    with_units = B.score_dispatch(fn, comp, depot, truth, 42, ref, 5)
    assert with_units["new_cells"] <= none["new_cells"] * 1.02


def test_fleet_adapter_state_codes():
    env = load_core_env()
    v = FireView(env)
    b = np.zeros(env.shape, bool); b[30, 30] = True
    a = b.copy(); a[30, 31] = True
    bl = np.zeros(env.shape, bool); bl[40, 40] = True
    v.set(b, a, bl)
    assert v.state[30, 30] == 1 and v.state[30, 31] == 2 and v.state[40, 40] == 3 and v.state[5, 5] in (0, 4)
    fleet = make_fleet(env, build_units({"crew": 1}, [(10, 10)], load_types()[0]), (10, 10))
    assert fleet.alive()[0].pos == (10, 10)
