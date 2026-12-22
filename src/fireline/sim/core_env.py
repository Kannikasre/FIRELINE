"""The 64x64 core environment (terrain from core_reference) used by the new simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from fireline.data import service
from fireline.data.pipeline import DEFAULT_STEPS, run_pipeline

N = 64
CELL_M = 100.0


@dataclass
class Env:
    """Arrays are indexed [row, col]; row = y_m/100 (north), col = x_m/100 (east)."""
    elevation: np.ndarray
    fuel_density: np.ndarray
    fuel_moisture: np.ndarray
    burnable: np.ndarray
    land_cover_code: np.ndarray = field(default=None)  # 0 rock, 1 grass, 2 shrub, 3 forest
    cell_m: float = CELL_M

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation.shape  # type: ignore[return-value]


@lru_cache(maxsize=1)
def load_core_env() -> Env:
    """Cleaned core terrain (same pipeline as the Data page). Cached; treat as read-only."""
    import pandas as pd
    service.ensure_blackout_raw()
    raw = pd.read_csv(service.RAW_BLACKOUT / "core_reference" / "terrain.csv")
    m, _ = service.auto_mapping(raw, "terrain")
    res = run_pipeline(raw, m, DEFAULT_STEPS["terrain"])

    def g(k: str) -> np.ndarray:
        return np.array([[np.nan if v is None else v for v in r] for r in res.layers[k]], dtype=float)
    lc = g("land_cover_code")
    env = Env(g("elevation"), g("fuel_density"), g("fuel_moisture"), lc != 0, lc.astype(int))
    for a in (env.elevation, env.fuel_density, env.fuel_moisture):
        a.setflags(write=False)
    return env


def flat_env(n: int = 64, fuel: float = 0.6, moisture: float = 0.15, elev: float = 1000.0) -> Env:
    """Synthetic uniform terrain for physics sanity tests."""
    full = np.full((n, n), 1.0)
    return Env(full * elev, full * fuel, full * moisture, np.ones((n, n), bool), np.full((n, n), 2, int))
