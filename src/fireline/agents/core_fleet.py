"""Adapters that let the Fleet executor (movement, capacity, cooldown, refill, safety) run on the 64x64 core engine.

Fleet only needs a terrain object (elevation, fuel, cell size, shape) and a 'sim' object with a `.state` array and `.suppress(mask)`.
`FireView` is that object; it turns the engine's arrival-step state into the state codes Fleet understands and collects the
suppression masks a step produced, so the caller can apply them to one fire (the real one) or to every member of a forecast ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fireline.agents.fleet import Fleet
from fireline.agents.units import Unit
from fireline.sim.ca import BURNING, BURNT, SUPPRESSED, UNBURNT
from fireline.sim.core_env import Env

NON_FUEL = 4


@dataclass(frozen=True)
class FleetEnv:
    elevation: np.ndarray
    fuel: np.ndarray                 # 0 = rock (impassable to ground units, never burns), 1 = burnable
    cell_size_m: float
    shape: tuple[int, int]


def fleet_env(env: Env) -> FleetEnv:
    return FleetEnv(np.asarray(env.elevation, float), env.burnable.astype(int), float(env.cell_m), env.shape)


class FireView:
    """What the fleet 'sees'. state codes: 0 unburnt, 1 burning, 2 burnt-out, 3 treated (cannot ignite), 4 rock."""

    def __init__(self, env: Env) -> None:
        self.env = env
        self.state = np.zeros(env.shape, dtype=np.uint8)
        self.pending = np.zeros(env.shape, dtype=bool)

    def set(self, burning: np.ndarray, affected: np.ndarray, blocked: np.ndarray) -> None:
        s = np.full(self.env.shape, UNBURNT, dtype=np.uint8)
        s[blocked & ~affected] = SUPPRESSED
        s[affected] = BURNT
        s[burning] = BURNING
        s[~self.env.burnable] = NON_FUEL
        self.state = s

    def suppress(self, mask: np.ndarray) -> None:
        self.pending |= mask

    def take(self) -> np.ndarray:
        m, self.pending = self.pending, np.zeros(self.env.shape, dtype=bool)
        return m


def make_fleet(env: Env, units: list[Unit], depot: tuple[int, int], log: bool = True) -> Fleet:
    return Fleet(fleet_env(env), units, depot, log=log)  # type: ignore[arg-type]
