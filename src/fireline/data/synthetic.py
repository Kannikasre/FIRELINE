"""Synthetic terrain for tests and offline demos ONLY.

Everything produced here has is_synthetic=True and must be labelled SYNTHETIC
wherever it is shown. It is never used for reported results.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from fireline.sim.environment import Environment, Weather


def synthetic_environment(
    seed: int = 0,
    steps: int = 144,
    size: int = 64,
    relief_m: float = 250.0,
    weather: Weather | None = None,
) -> Environment:
    rng = np.random.default_rng(seed)
    z = gaussian_filter(rng.standard_normal((size, size)), sigma=8.0)
    z = (z - z.min()) / (z.max() - z.min())
    elevation = 2000.0 + relief_m * z

    veg = gaussian_filter(rng.standard_normal((size, size)), sigma=4.0)
    q = np.quantile(veg, [0.2, 0.45, 0.85])
    fuel = np.select([veg < q[0], veg < q[1], veg < q[2]], [1, 2, 3], default=4).astype(np.int64)
    low = z < np.quantile(z, 0.04)
    fuel[low] = 0  # water in the lowest cells
    return Environment(
        elevation=elevation,
        fuel=fuel,
        weather=weather or Weather.constant(steps),
        is_synthetic=True,
        label=f"SYNTHETIC seed={seed}",
    )


def flat_uniform_environment(
    fuel_class: int = 2, steps: int = 144, size: int = 64, weather: Weather | None = None
) -> Environment:
    return Environment(
        elevation=np.full((size, size), 2000.0),
        fuel=np.full((size, size), fuel_class, dtype=np.int64),
        weather=weather or Weather.constant(steps),
        is_synthetic=True,
        label="SYNTHETIC flat uniform",
    )
