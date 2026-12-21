"""Scripted weather events (wind shift, wind ramp, gust, moisture drop)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fireline.sim.environment import Weather


@dataclass(frozen=True)
class WindShift:
    at_step: int
    new_from: float
    ramp_steps: int = 0


@dataclass(frozen=True)
class WindRamp:
    at_step: int
    new_speed: float
    ramp_steps: int = 6


@dataclass(frozen=True)
class Gust:
    at_step: int
    duration_steps: int
    extra_speed: float


@dataclass(frozen=True)
class MoistureDrop:
    """Drier air: relative humidity is reduced by `rh_drop` points from `at_step` on."""

    at_step: int
    rh_drop: float


Event = WindShift | WindRamp | Gust | MoistureDrop


def _ramp(arr: np.ndarray, start: int, steps: int, target: float, circular: bool) -> None:
    n = len(arr)
    base = arr[min(start, n - 1)]
    for k in range(start, n):
        f = 1.0 if steps <= 0 else min(1.0, (k - start + 1) / steps)
        if circular:
            diff = (target - base + 180.0) % 360.0 - 180.0
            arr[k] = (base + f * diff) % 360.0
        else:
            arr[k] = base + f * (target - base)


def apply_events(weather: Weather, events: list[Event]) -> Weather:
    ws, wd = weather.wind_speed.copy(), weather.wind_from.copy()
    rh = weather.rh.copy()
    for ev in events:
        if isinstance(ev, WindShift):
            _ramp(wd, ev.at_step, ev.ramp_steps, ev.new_from, circular=True)
        elif isinstance(ev, WindRamp):
            _ramp(ws, ev.at_step, ev.ramp_steps, ev.new_speed, circular=False)
        elif isinstance(ev, Gust):
            ws[ev.at_step : ev.at_step + ev.duration_steps] += ev.extra_speed
        elif isinstance(ev, MoistureDrop):
            rh[ev.at_step :] = np.clip(rh[ev.at_step :] - ev.rh_drop, 1.0, 100.0)
    return Weather(ws, wd, weather.temp_c.copy(), rh, weather.precip_mm_h.copy())
