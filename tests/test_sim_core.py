"""Phase 2 physics sanity suite for the 64x64 core simulator."""
import itertools
import time
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.stats import spearmanr

from fireline.core.config import ROOT
from fireline.sim.arrival_ref import travel_times
from fireline.sim.core_env import Env, flat_env, load_core_env
from fireline.sim.engine import SimParams, Simulation, Wind, apply_events, simulate

needs_models = pytest.mark.skipif(not (ROOT / "models" / "core_logistic.json").exists(), reason="run the training step first")
pytestmark = needs_models
C0 = (32, 32)


def run(env, wind, steps=20, members=60, seed=3, params=None):
    return simulate(env, [C0], wind, steps, params or SimParams(), members, seed)


def extent(res, t, direction):
    """Mean over members of the farthest affected cell from C0 along an axis direction."""
    a = res.affected(t)
    dr, dc = direction
    best = []
    for m in a:
        rr, cc = np.nonzero(m)
        proj = (rr - C0[0]) * dr + (cc - C0[1]) * dc
        best.append(proj.max())
    return float(np.mean(best))


def test_downwind_faster_than_upwind():
    _, res = run(flat_env(), Wind.constant(8.0, 270.0))     # wind FROM the west blows toward the east (+col)
    assert extent(res, 20, (0, 1)) > extent(res, 20, (0, -1)) + 2


def test_uphill_faster_than_downhill():
    env = flat_env()
    env.elevation = 1000.0 + 25.0 * np.arange(64)[:, None] * np.ones((64, 64))  # rises with row (north)
    _, res = run(env, Wind.constant(0.0, 0.0))
    assert extent(res, 20, (1, 0)) > extent(res, 20, (-1, 0)) + 2


def test_zero_spread_on_non_fuel_and_wall_blocks():
    env = flat_env()
    env.burnable = env.burnable.copy()
    env.burnable[:, 40] = False                             # a one-cell-wide wall: neighbours cannot jump it
    _, res = run(env, Wind.constant(10.0, 270.0), steps=50)
    assert (res.arrival[:, :, 40] == -1).all() and (res.arrival[:, :, 41:] == -1).all()
    assert (res.arrival[:, :, :40] >= 0).any()


def test_near_circular_without_wind_on_flat_terrain():
    _, res = run(flat_env(), Wind.constant(0.0, 0.0), steps=22, members=80)
    p = res.affected(22).mean(0)
    rr, cc = np.indices(p.shape)
    pts = np.c_[(rr - C0[0]).ravel(), (cc - C0[1]).ravel()] * p.ravel()[:, None]
    cov = (pts.T @ pts) / (p.sum() ** 2) if False else np.cov(np.c_[(rr - C0[0]).ravel(), (cc - C0[1]).ravel()].T, aweights=p.ravel() + 1e-12)
    ev = np.linalg.eigvalsh(cov)
    assert ev[1] / ev[0] < 1.12
    axis = np.mean([extent(res, 22, d) for d in [(1, 0), (-1, 0), (0, 1), (0, -1)]])
    diag = np.mean([extent(res, 22, (a / np.sqrt(2), b / np.sqrt(2))) for a in (1, -1) for b in (1, -1)])
    assert 0.9 < diag / axis < 1.1          # same reach in metres along axes and diagonals


def test_area_monotone_and_burning_subset_of_affected():
    sim, res = run(load_core_env(), Wind.constant(6.0, 75.0), steps=40, members=20)
    areas = [res.affected(t).sum((1, 2)) for t in range(41)]
    assert all((b >= a).all() for a, b in itertools.pairwise(areas))
    for t in (10, 25, 40):
        assert (~sim.burning(t) | sim.affected(t)).all()
    assert (res.arrival[:, ~load_core_env().burnable] == -1).all()


def test_deterministic_given_seed_and_seed_matters():
    env = load_core_env()
    a = run(env, Wind.constant(7.0, 75.0), 30, 8, seed=5)[1].arrival
    b = run(env, Wind.constant(7.0, 75.0), 30, 8, seed=5)[1].arrival
    c = run(env, Wind.constant(7.0, 75.0), 30, 8, seed=6)[1].arrival
    assert (a == b).all() and (a != c).any()


def test_rotation_consistency_exact_with_dijkstra_and_statistical_with_ca():
    rng = np.random.default_rng(0)
    env = flat_env()
    env.elevation = 1000 + 30 * rng.random((64, 64)).cumsum(0) / 8
    env.fuel_density = 0.3 + 0.5 * rng.random((64, 64))
    rot = Env(np.rot90(env.elevation).copy(), np.rot90(env.fuel_density).copy(), np.rot90(env.fuel_moisture).copy(),
              np.rot90(env.burnable).copy(), np.rot90(env.land_cover_code).copy())
    src, src_rot = (20, 40), (63 - 40, 20)       # (r, c) -> (R-1-c, r) under np.rot90
    t0 = travel_times(env, [src], 7.0, 100.0)
    t1 = travel_times(rot, [src_rot], 7.0, 190.0)  # bearings rotate by +90 degrees
    assert np.allclose(np.rot90(t0), t1, rtol=1e-6)
    a0 = simulate(env, [src], Wind.constant(7.0, 100.0), 25, SimParams(), 150, 1)[1].affected(25).sum((1, 2)).mean()
    a1 = simulate(rot, [src_rot], Wind.constant(7.0, 190.0), 25, SimParams(), 150, 2)[1].affected(25).sum((1, 2)).mean()
    assert abs(a0 - a1) / a0 < 0.08


def test_dijkstra_reference_agrees_with_automaton():
    env = load_core_env()
    _, res = simulate(env, [(31, 31)], Wind.constant(8.0, 75.0), 60, SimParams(), 200, 4)
    arr = np.where(res.arrival >= 0, res.arrival, np.nan)
    reach = (res.arrival >= 0).mean(0)
    mean_arr = np.nanmean(arr, axis=0)
    dj = travel_times(env, [(31, 31)], 8.0, 75.0)
    m = (reach > 0.9) & np.isfinite(dj) & (dj > 0)
    assert m.sum() > 100
    rho = spearmanr(mean_arr[m], dj[m]).statistic
    ratio = float(np.median(mean_arr[m] / dj[m]))
    assert rho > 0.95 and 0.4 < ratio <= 1.05      # CA mean arrival is earlier than min-of-means (Jensen), never later by much


def test_treatment_blocks_ignition_and_extinguishes():
    env = flat_env()
    sim = Simulation(env, SimParams(), 5, 1)
    sim.ignite([C0])
    for _ in range(6):
        sim.step(0.0, 0.0)
    mask = np.zeros((64, 64), bool)
    mask[26:39, 26:39] = True
    n_before = sim.burning().sum()
    sim.treat(mask)
    assert n_before > 5 and not (sim.burning() & mask).any()
    for _ in range(15):
        sim.step(0.0, 0.0)
    aff = sim.affected()
    inside_new = aff & mask & (sim.arrival > 6)
    assert not inside_new.any()


def test_scripted_events_change_the_schedule():
    w = apply_events(Wind.constant(5.0, 90.0, 60), [{"step": 20, "type": "wind_shift", "deg": 200},
                                                    {"step": 30, "type": "gust", "steps": 3, "factor": 2.0},
                                                    {"step": 40, "type": "moisture_drop", "delta": 0.08}])
    assert w.at(10)[1] == 90 and w.at(25)[1] == 200 and w.at(31)[0] == 10.0 and w.at(45)[2] == pytest.approx(-0.08)
    _, base = run(flat_env(), Wind.constant(5.0, 270.0), 22, 80)
    _, shifted = run(flat_env(), apply_events(Wind.constant(5.0, 270.0, 60), [{"step": 8, "type": "wind_shift", "deg": 0.0}]), 22, 80)
    assert extent(base, 22, (-1, 0)) < 28                                  # not saturated at the grid edge
    assert extent(shifted, 22, (-1, 0)) > extent(base, 22, (-1, 0)) + 1    # wind from the north later pushes the fire south


def test_physics_models_obey_the_same_directional_rules():
    for p in (SimParams(model="physics"), SimParams(model="physics", elliptical=True)):
        _, res = run(flat_env(), Wind.constant(8.0, 270.0), params=p)
        assert extent(res, 20, (0, 1)) > extent(res, 20, (0, -1)) + 2


def test_performance_budgets():
    env = load_core_env()
    t = time.perf_counter()
    simulate(env, [(31, 31)], Wind.constant(8.0, 75.0), 72, SimParams(), 1, 1)
    single = time.perf_counter() - t
    t = time.perf_counter()
    simulate(env, [(31, 31)], Wind.constant(8.0, 75.0), 72, SimParams(), 100, 1)
    ens = time.perf_counter() - t
    assert single < 1.0 and ens < 8.0, (single, ens)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(speed=st.floats(0, 20), deg=st.floats(0, 359), seed=st.integers(0, 10_000), k=st.floats(0.3, 2.0), d=st.integers(2, 12))
def test_invariants_hold_for_random_weather(speed, deg, seed, k, d):
    env = load_core_env()
    sim, res = simulate(env, [(31, 31)], Wind.constant(speed, deg), 25, replace(SimParams(), rate_scale=k, burn_steps=d), 4, seed)
    assert (res.arrival[:, ~env.burnable] == -1).all()
    assert (res.arrival[res.arrival >= 0] <= 25).all()
    prev = 0
    for t in range(26):
        n = res.affected(t).sum()
        assert n >= prev
        prev = n
        assert (~sim.burning(t) | sim.affected(t)).all()
