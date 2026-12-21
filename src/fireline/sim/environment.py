"""Typed environment: static terrain/fuel layers plus 10-minute weather series."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Weather:
    """Weather at the simulation step (10 min). Wind direction is the compass
    bearing the wind blows FROM (0 = north, 90 = east)."""

    wind_speed: np.ndarray  # m/s at 10 m, shape [T]
    wind_from: np.ndarray  # degrees, shape [T]
    temp_c: np.ndarray  # shape [T]
    rh: np.ndarray  # percent, shape [T]
    precip_mm_h: np.ndarray  # shape [T]

    def __post_init__(self) -> None:
        n = len(self.wind_speed)
        for a in (self.wind_from, self.temp_c, self.rh, self.precip_mm_h):
            if len(a) != n:
                raise ValueError("weather arrays must share one length")

    def __len__(self) -> int:
        return len(self.wind_speed)

    def at(self, k: int) -> tuple[float, float, float, float, float]:
        i = min(k, len(self) - 1)
        return (
            float(self.wind_speed[i]),
            float(self.wind_from[i]),
            float(self.temp_c[i]),
            float(self.rh[i]),
            float(self.precip_mm_h[i]),
        )

    @staticmethod
    def constant(
        steps: int,
        wind_speed: float = 3.0,
        wind_from: float = 270.0,
        temp_c: float = 28.0,
        rh: float = 30.0,
        precip_mm_h: float = 0.0,
    ) -> Weather:
        def full(v: float) -> np.ndarray:
            return np.full(steps, v, dtype=np.float64)

        return Weather(full(wind_speed), full(wind_from), full(temp_c), full(rh), full(precip_mm_h))


@dataclass(frozen=True)
class Environment:
    elevation: np.ndarray  # m, [H, W]
    fuel: np.ndarray  # int class ids, 0 = non-fuel, [H, W]
    weather: Weather
    cell_size_m: float = 100.0
    moisture_offset: np.ndarray | None = None  # added to dead-fuel moisture, fraction
    is_synthetic: bool = False
    label: str = field(default="")

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation.shape  # type: ignore[return-value]

    def with_weather(self, weather: Weather) -> Environment:
        return replace(self, weather=weather)
