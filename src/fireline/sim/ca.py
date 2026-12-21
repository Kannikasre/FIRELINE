"""Stochastic cellular automaton driven by rate of spread.

A burning cell i ignites neighbour j within a step with probability
p_ij = 1 - exp(-R_ij * dt / d_ij). Independent sources combine exactly through
their hazards, so P(j ignites) = 1 - exp(-sum_i R_ij * dt / d_ij).
"""
from __future__ import annotations

import numpy as np

from fireline.sim.environment import Environment
from fireline.sim.fuels import FuelTable, load_fuels
from fireline.sim.spread import (
    OFFSETS,
    distances,
    equilibrium_moisture,
    ros_field,
    terrain_gradient,
)

UNBURNT, BURNING, BURNT, SUPPRESSED, NON_FUEL = 0, 1, 2, 3, 4


def _shift_add(dst: np.ndarray, src: np.ndarray, dr: int, dc: int) -> None:
    """dst[r+dr, c+dc] += src[r, c] where both indices are inside the grid."""
    h, w = src.shape
    rs, re = max(0, -dr), min(h, h - dr)
    cs, ce = max(0, -dc), min(w, w - dc)
    dst[rs + dr : re + dr, cs + dc : ce + dc] += src[rs:re, cs:ce]


class Simulation:
    def __init__(
        self,
        env: Environment,
        ignitions: list[tuple[int, int]],
        seed: int = 0,
        dt_min: float = 10.0,
        dynamic_moisture: bool = True,
        burn_scale: float = 1.0,
        table: FuelTable | None = None,
    ) -> None:
        self.env = env
        self.table = table or load_fuels()
        self.dt = dt_min
        self.dynamic_moisture = dynamic_moisture
        self.rng = np.random.default_rng(seed)
        h, w = env.shape
        self.step_idx = 0
        self.state = np.where(env.fuel == 0, NON_FUEL, UNBURNT).astype(np.uint8)
        self.time_since_ignition = np.zeros((h, w), dtype=np.float32)
        self.ignition_time = np.full((h, w), -1.0, dtype=np.float32)
        self.intensity = np.zeros((h, w), dtype=np.float32)
        self.burn_duration = self.table.burn_min[env.fuel] * burn_scale
        self._dist = distances(env.cell_size_m)
        self._grad = terrain_gradient(env.elevation, env.cell_size_m)
        _, _, t0, rh0, _ = env.weather.at(0)
        offset = env.moisture_offset if env.moisture_offset is not None else 0.0
        self.moisture = np.full((h, w), equilibrium_moisture(t0, rh0)) + offset
        self.moisture = np.clip(self.moisture, 0.01, 0.6)
        for r, c in ignitions:
            if self.state[r, c] != UNBURNT:
                raise ValueError(f"ignition ({r},{c}) is not on burnable fuel")
            self.state[r, c] = BURNING
            self.ignition_time[r, c] = 0.0

    @property
    def time_min(self) -> float:
        return self.step_idx * self.dt

    def burned_cells(self) -> int:
        return int((self.ignition_time >= 0).sum())

    def burned_area_ha(self) -> float:
        return self.burned_cells() * (self.env.cell_size_m / 100.0) ** 2

    def active_cells(self) -> int:
        return int((self.state == BURNING).sum())

    def contained(self) -> bool:
        return self.active_cells() == 0

    def _update_moisture(self, temp_c: float, rh: float, precip: float) -> None:
        g = self.table.g
        target = (
            g["rain_saturation"]
            if precip >= g["rain_threshold_mm_h"]
            else equilibrium_moisture(temp_c, rh)
        )
        lag = 1.0 - np.exp(-self.dt / g["moisture_tau_min"])
        self.moisture = np.clip(self.moisture + (target - self.moisture) * lag, 0.01, 0.6)

    def spread_rates(self) -> np.ndarray:
        ws, wd, *_ = self.env.weather.at(self.step_idx)
        return ros_field(
            self.env.elevation, self.env.fuel, self.moisture, ws, wd,
            self.table, self.env.cell_size_m, self._grad,
        )

    def suppress(self, mask: np.ndarray) -> int:
        """Make cells non-flammable. Returns the number of cells changed."""
        hit = mask & ((self.state == UNBURNT) | (self.state == BURNING))
        self.state[hit] = SUPPRESSED
        self.intensity[hit] = 0.0
        return int(hit.sum())

    def clone(self, seed: int) -> Simulation:
        """Independent copy of the current state with a fresh random stream."""
        c = object.__new__(Simulation)
        c.__dict__.update(self.__dict__)
        for name in ("state", "time_since_ignition", "ignition_time", "intensity", "moisture"):
            setattr(c, name, getattr(self, name).copy())
        c.rng = np.random.default_rng(seed)
        return c

    def source_hazard(self, rates: np.ndarray) -> np.ndarray:
        """Per-direction hazard emitted by each burning cell this step, shape [8, H, W]."""
        burning = self.state == BURNING
        return np.stack(
            [np.where(burning, rates[k] * self.dt / self._dist[k], 0.0) for k in range(8)]
        )

    def ignition_hazard(self, rates: np.ndarray | None = None) -> np.ndarray:
        """Total hazard arriving at every cell this step (before the exp transform)."""
        x = self.source_hazard(self.spread_rates() if rates is None else rates)
        hazard = np.zeros(self.state.shape)
        for k, (dr, dc) in enumerate(OFFSETS):
            _shift_add(hazard, x[k], dr, dc)
        return hazard

    def step(self) -> None:
        _, _, temp, rh, precip = self.env.weather.at(self.step_idx)
        if self.dynamic_moisture:
            self._update_moisture(temp, rh, precip)
        rates = self.spread_rates()
        burning = self.state == BURNING

        hazard = self.ignition_hazard(rates)
        p_ign = 1.0 - np.exp(-hazard)
        draw = self.rng.random(self.state.shape)  # always drawn: common random numbers
        newly = (self.state == UNBURNT) & (draw < p_ign)

        g = self.table.g
        head = rates.max(axis=0) / 60.0  # m/s
        self.intensity = np.where(
            burning, g["heat_kj_per_kg"] * self.table.load[self.env.fuel] * head, 0.0
        ).astype(np.float32)

        self.time_since_ignition[burning] += self.dt
        done = burning & (self.time_since_ignition >= self.burn_duration)
        self.state[done] = BURNT
        self.intensity[done] = 0.0
        self.step_idx += 1
        self.state[newly] = BURNING
        self.time_since_ignition[newly] = 0.0
        self.ignition_time[newly] = self.time_min

    def run(self, steps: int, stop_when_contained: bool = True) -> None:
        for _ in range(steps):
            if stop_when_contained and self.contained():
                break
            self.step()
