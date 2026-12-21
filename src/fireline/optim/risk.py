"""Risk models behind one interface: RiskModel.predict(env, sim, t) -> per-cell burn probability."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from fireline.sim.ca import Simulation
from fireline.sim.environment import Environment


class RiskModel(Protocol):
    name: str

    def predict(self, env: Environment, sim: Simulation, t: int) -> np.ndarray: ...


class UniformRisk:
    """No risk information: every cell counts equally."""

    name = "none"

    def predict(self, env: Environment, sim: Simulation, t: int) -> np.ndarray:
        return np.ones(env.shape)


class PhysicsRisk:
    """Burn probability from K no-response rollouts of the simulator over `horizon` steps."""

    name = "physics"

    def __init__(self, rollouts: int = 8, horizon: int = 12, refresh_every: int = 3, seed: int = 99) -> None:
        self.k, self.h, self.every, self.seed = rollouts, horizon, refresh_every, seed
        self._cache: tuple[int, np.ndarray] | None = None

    def predict(self, env: Environment, sim: Simulation, t: int) -> np.ndarray:
        if self._cache is not None and t - self._cache[0] < self.every and t >= self._cache[0]:
            return self._cache[1]
        hits = np.zeros(env.shape)
        for k in range(self.k):
            c = sim.clone(self.seed + 1000 * t + k)
            c.run(self.h, stop_when_contained=False)
            hits += c.ignition_time >= 0
        prob = hits / self.k
        self._cache = (t, prob)
        return prob
