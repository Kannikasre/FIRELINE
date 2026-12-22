"""Terrain feature engineering on the 64x64 grid. Row index grows with y_m (northward); cell size 100 m."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def terrain_features(elev: np.ndarray, cell_m: float = 100.0) -> dict[str, np.ndarray]:
    """slope_deg (0..90), aspect_deg (compass bearing the slope faces, 0=N clockwise; NaN on flat), curvature (1/m),
    ruggedness (std of elevation in a 3x3 window, m)."""
    dz_dy, dz_dx = np.gradient(elev, cell_m)       # axis0 = north, axis1 = east
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    # downslope direction vector = -gradient; bearing from north clockwise = atan2(east, north)
    aspect = np.degrees(np.arctan2(-dz_dx, -dz_dy)) % 360
    aspect = np.where(np.hypot(dz_dx, dz_dy) < 1e-6, np.nan, aspect)
    curv = ndimage.laplace(elev, mode="nearest") / cell_m**2
    mean = ndimage.uniform_filter(elev, 3, mode="nearest")
    rug = np.sqrt(np.maximum(ndimage.uniform_filter(elev**2, 3, mode="nearest") - mean**2, 0))
    return {"slope_deg": slope, "aspect_deg": aspect, "curvature": curv, "ruggedness_m": rug}


def wind_slope_alignment(wind_from_deg: float, aspect_deg: np.ndarray, slope_deg: np.ndarray) -> np.ndarray:
    """cos of the angle between the wind's travel direction and the uphill direction, scaled by slope (0..1).
    Positive: wind blows up the slope (spread-enhancing). Assumes wind_from_deg is a compass 'from' bearing."""
    wind_to = (wind_from_deg + 180) % 360
    uphill = (aspect_deg + 180) % 360
    a = np.cos(np.radians(wind_to - uphill))
    return np.nan_to_num(a * np.sin(np.radians(slope_deg)))


def idw(points_rc: np.ndarray, values: np.ndarray, power: float = 2.0, shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    rr, cc = np.indices(shape)
    d2 = (rr[..., None] - points_rc[:, 0]) ** 2 + (cc[..., None] - points_rc[:, 1]) ** 2 + 1e-9
    w = d2 ** (-power / 2)
    return (w * values).sum(-1) / w.sum(-1)
