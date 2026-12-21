"""Physics sanity and property tests for the fire simulator (synthetic terrain only)."""
from __future__ import annotations

import time

import numpy as np

from fireline.data.synthetic import flat_uniform_environment, synthetic_environment
from fireline.sim.arrival import arrival_times
from fireline.sim.ca import BURNING, BURNT, NON_FUEL, SUPPRESSED, UNBURNT, Simulation
from fireline.sim.events import Gust, MoistureDrop, WindRamp, WindShift, apply_events
from fireline.sim.environment import Weather
from fireline.sim.fuels import load_fuels
from fireline.sim.spread import OFFSETS, ros_field

TABLE = load_fuels()
N, NE, E, SE, S, SW, W, NW = range(8)


def _rates(env, wind=0.0, wind_from=270.0, m=0.08):
    return ros_field(env.elevation, env.fuel, np.full(env.shape, m), wind, wind_from, TABLE)


def test_downwind_faster_than_upwind() -> None:
    r = _rates(flat_uniform_environment(), wind=5.0, wind_from=270.0)  # wind blows toward east
    c = (32, 32)
    assert r[(E, *c)] > r[(W, *c)] * 2.0
    assert r[(E, *c)] > r[(N, *c)] > r[(W, *c)]


def test_uphill_faster_than_downhill() -> None:
    env = flat_uniform_environment()
    rows = np.arange(64)[:, None] * np.ones((1, 64))
    elevation = 2000.0 + (63 - rows) * 20.0  # rises toward the north (row 0)
    env = type(env)(elevation, env.fuel, env.weather, is_synthetic=True)
    r = _rates(env)
    assert r[(N, 32, 32)] > r[(S, 32, 32)] * 2.0


def test_zero_wind_flat_is_isotropic() -> None:
    r = _rates(flat_uniform_environment())
    assert np.allclose(r[:, 32, 32], r[0, 32, 32])


def test_rate_monotone_in_wind_and_moisture() -> None:
    env = flat_uniform_environment()
    heads = [_rates(env, wind=w)[(E, 32, 32)] for w in (0, 1, 2, 4, 8, 12)]
    assert all(b > a for a, b in zip(heads, heads[1:]))
    moist = [_rates(env, wind=4.0, m=m)[(E, 32, 32)] for m in (0.02, 0.06, 0.1, 0.15, 0.2, 0.3)]
    assert all(b < a for a, b in zip(moist, moist[1:]))
    assert moist[-1] == 0.0  # at or above extinction moisture (0.25 for shrub)


def test_non_fuel_has_zero_rate() -> None:
    env = synthetic_environment(1)
    r = _rates(env, wind=4.0)
    assert np.all(r[:, env.fuel == 0] == 0.0)


def test_rotation_by_90_degrees_rotates_rates() -> None:
    env = synthetic_environment(3)
    r = ros_field(env.elevation, env.fuel, np.full(env.shape, 0.08), 4.0, 250.0, TABLE)
    # clockwise rotation: north -> east, so compass wind-from bearing gains +90
    r2 = ros_field(
        np.rot90(env.elevation, -1), np.rot90(env.fuel, -1), np.full(env.shape, 0.08),
        4.0, 340.0, TABLE,
    )
    for k in range(8):
        assert np.allclose(np.rot90(r[k], -1), r2[(k + 2) % 8], atol=1e-9)


def test_no_spread_across_non_fuel_wall() -> None:
    env = flat_uniform_environment()
    fuel = env.fuel.copy()
    fuel[:, 40] = 0
    env = type(env)(env.elevation, fuel, Weather.constant(144, 6.0, 270.0), is_synthetic=True)
    sim = Simulation(env, [(32, 20)], seed=1)
    sim.run(144, stop_when_contained=False)
    assert sim.burned_cells() > 100
    assert np.all(sim.ignition_time[:, 41:] < 0)
    assert np.all(sim.state[:, 40] == NON_FUEL)


def test_ignition_on_non_fuel_rejected() -> None:
    env = synthetic_environment(1)
    r, c = map(int, np.argwhere(env.fuel == 0)[0])
    try:
        Simulation(env, [(r, c)])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_deterministic_given_seed() -> None:
    env = synthetic_environment(2)
    a = Simulation(env, [(32, 32)], seed=5)
    b = Simulation(env, [(32, 32)], seed=5)
    c = Simulation(env, [(32, 32)], seed=6)
    for s in (a, b, c):
        s.run(60)
    assert np.array_equal(a.state, b.state) and np.array_equal(a.ignition_time, b.ignition_time)
    assert not np.array_equal(a.ignition_time, c.ignition_time)


def _check_invariants(env, seed: int) -> None:
    ignition = np.argwhere(env.fuel > 0)[seed % int((env.fuel > 0).sum())]
    sim = Simulation(env, [tuple(int(x) for x in ignition)], seed=seed)
    prev_burned, prev_state = 0, sim.state.copy()
    for _ in range(80):
        sim.step()
        burned = sim.burned_cells()
        assert burned >= prev_burned  # burned area never decreases
        assert not np.any((prev_state == BURNT) & (sim.state != BURNT))
        assert not np.any((prev_state == NON_FUEL) & (sim.state != NON_FUEL))
        assert np.all((sim.ignition_time >= 0) == np.isin(sim.state, (BURNING, BURNT)))
        assert np.all(sim.intensity[sim.state != BURNING] == 0)
        prev_burned, prev_state = burned, sim.state.copy()


def test_invariants_over_random_environments() -> None:
    rng = np.random.default_rng(123)
    for i in range(12):
        w = Weather.constant(
            200, float(rng.uniform(0, 12)), float(rng.uniform(0, 360)),
            float(rng.uniform(15, 40)), float(rng.uniform(10, 80)),
        )
        _check_invariants(synthetic_environment(i, weather=w), seed=i)


def test_suppression_stops_cells_and_is_permanent() -> None:
    env = flat_uniform_environment(weather=Weather.constant(144, 5.0, 270.0))
    sim = Simulation(env, [(32, 10)], seed=2)
    block = np.zeros(env.shape, dtype=bool)
    block[:, 30:34] = True
    assert sim.suppress(block) == 4 * 64
    sim.run(144, stop_when_contained=False)
    assert np.all(sim.state[:, 30:34] == SUPPRESSED)
    assert np.all(sim.ignition_time[:, 34:] < 0)


def test_dynamic_moisture_responds_to_rain_and_drying() -> None:
    wet = Weather.constant(60, 3.0, 270.0, 28.0, 90.0, precip_mm_h=2.0)
    dry = Weather.constant(60, 3.0, 270.0, 38.0, 15.0)
    mw = Simulation(flat_uniform_environment(weather=wet), [(5, 5)])
    md = Simulation(flat_uniform_environment(weather=dry), [(5, 5)])
    for _ in range(40):
        mw._update_moisture(28.0, 90.0, 2.0)
        md._update_moisture(38.0, 15.0, 0.0)
    assert mw.moisture.mean() > 0.3 > md.moisture.mean()


def _ca_vs_reference(wind: float, ign: tuple[int, int], runs: int = 40):
    env = flat_uniform_environment(2, weather=Weather.constant(144, wind, 270.0, 28.0, 30.0))
    arr = []
    for seed in range(runs):
        s = Simulation(env, [ign], seed=seed, dynamic_moisture=False, burn_scale=1000.0)
        s.run(144, stop_when_contained=False)
        arr.append(np.where(s.ignition_time >= 0, s.ignition_time, np.nan))
    arr = np.stack(arr)
    reached = np.all(~np.isnan(arr), axis=0)
    mean_ca = np.nanmean(np.where(reached, arr, np.nan), axis=0)
    m = np.full(env.shape, s.moisture[0, 0])
    ref = arrival_times(ros_field(env.elevation, env.fuel, m, wind, 270.0, TABLE), env.fuel, [ign])
    return mean_ca, ref, reached


def test_ca_vs_dijkstra_no_wind() -> None:
    """With exponential waiting times the CA front is faster than the deterministic
    minimum travel time (never slower by more than one step) but has the same shape."""
    mean_ca, ref, reached = _ca_vs_reference(0.0, (32, 32))
    ok = reached & (ref > 0) & (ref < 1300)
    assert ok.sum() > 800
    assert np.all(mean_ca[ok] <= ref[ok] + 10.0)
    assert np.corrcoef(mean_ca[ok], ref[ok])[0, 1] > 0.98


def test_ca_vs_dijkstra_downwind_axis() -> None:
    mean_ca, ref, _ = _ca_vs_reference(4.0, (32, 10))
    axis = slice(14, 40)
    ratio = mean_ca[32, axis] / ref[32, axis]
    assert np.all((ratio > 0.6) & (ratio <= 1.0)), ratio
    assert np.all(np.diff(mean_ca[32, axis]) > 0)  # arrival increases downwind


def test_ca_saturates_at_one_cell_per_step() -> None:
    """When R*dt/d approaches 1 the discrete CA lags the continuous reference."""
    mean_ca, ref, _ = _ca_vs_reference(8.0, (32, 10), runs=30)
    axis = slice(14, 40)
    assert np.all(mean_ca[32, axis] / ref[32, axis] > 1.0)


def test_weather_events() -> None:
    w = Weather.constant(100, 4.0, 270.0, 28.0, 40.0)
    out = apply_events(w, [WindShift(30, 0.0, ramp_steps=10), WindRamp(60, 10.0, 5),
                           Gust(80, 3, 4.0), MoistureDrop(50, 20.0)])
    assert out.wind_from[29] == 270.0 and out.wind_from[40] == 0.0
    assert 270.0 < out.wind_from[35] or out.wind_from[35] < 90.0  # shortest way round, via 315
    assert out.wind_speed[70] == 10.0 and out.wind_speed[80] == 14.0 and out.wind_speed[83] == 10.0
    assert out.rh[49] == 40.0 and out.rh[50] == 20.0
    assert w.wind_from[40] == 270.0  # input untouched


def test_wind_shift_changes_spread_direction() -> None:
    w = apply_events(Weather.constant(144, 6.0, 270.0), [WindShift(36, 180.0)])
    env = flat_uniform_environment(2, weather=w)
    sim = Simulation(env, [(32, 12)], seed=0, dynamic_moisture=False, burn_scale=1000.0)
    sim.run(36, stop_when_contained=False)
    east_before = np.argwhere(sim.ignition_time >= 0)[:, 1].max()
    sim.run(60, stop_when_contained=False)
    cells = np.argwhere(sim.ignition_time >= 0)
    assert east_before > 14
    assert cells[:, 0].min() < 32 - 3  # after the shift the wind blows toward the north


def test_episode_time_budget() -> None:
    env = synthetic_environment(4, weather=Weather.constant(144, 6.0, 270.0, 32.0, 20.0))
    sim = Simulation(env, [(32, 32)], seed=0)
    t0 = time.perf_counter()
    sim.run(144, stop_when_contained=False)
    assert time.perf_counter() - t0 < 1.0
