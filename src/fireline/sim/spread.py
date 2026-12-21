"""Rate-of-spread model.

R_dir = R0 * (1 + phi) * f(m) * (1 - e) / (1 - e cos(theta))

phi is the magnitude of the vector sum of a wind term (along the wind direction)
and a slope term (along the upslope direction), as in Rothermel's vector
combination. theta is the angle between a spread direction and that head
direction; e is the eccentricity of the fire ellipse from the length-to-breadth
ratio (Anderson 1983) computed from the effective wind speed.
"""
from __future__ import annotations

import numpy as np

from fireline.sim.fuels import FuelTable

# Neighbour offsets (drow, dcol), row 0 = north: N, NE, E, SE, S, SW, W, NW.
OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1),
)
MS_TO_MPH = 2.23694


def distances(cell_size_m: float) -> np.ndarray:
    return np.array([cell_size_m * np.hypot(dr, dc) for dr, dc in OFFSETS])


def direction_vectors() -> np.ndarray:
    """Unit (east, north) vectors of the 8 offsets, shape [8, 2]."""
    v = np.array([(dc, -dr) for dr, dc in OFFSETS], dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def equilibrium_moisture(temp_c: float, rh: float) -> float:
    """Simard (1968) equilibrium moisture content of dead fine fuel, as a fraction."""
    t = temp_c * 9.0 / 5.0 + 32.0
    if rh < 10.0:
        emc = 0.03229 + 0.281073 * rh - 0.000578 * t * rh
    elif rh < 50.0:
        emc = 2.22749 + 0.160107 * rh - 0.014784 * t
    else:
        emc = 21.0606 + 0.005565 * rh**2 - 0.00035 * rh * t - 0.483199 * rh
    return max(emc, 1.0) / 100.0


def moisture_damping(m: np.ndarray, m_ext: np.ndarray) -> np.ndarray:
    """Rothermel moisture damping coefficient; 1 when dry, 0 at extinction."""
    r = np.clip(m / np.maximum(m_ext, 1e-9), 0.0, 1.0)
    eta = np.clip(1.0 - 2.59 * r + 5.11 * r**2 - 3.52 * r**3, 0.0, 1.0)
    return np.where(r >= 1.0, 0.0, eta)


def terrain_gradient(elevation: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Upslope vector components (east, north) as dz/dx, dz/dy, i.e. tan(slope)."""
    dz_drow, dz_dcol = np.gradient(elevation, cell)
    return dz_dcol, -dz_drow


def ros_field(
    elevation: np.ndarray,
    fuel: np.ndarray,
    moisture: np.ndarray,
    wind_speed: float,
    wind_from: float,
    table: FuelTable,
    cell_size_m: float = 100.0,
    grad: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Rate of spread in m/min for the 8 outgoing directions, shape [8, H, W].

    Spread is evaluated with the fuel and moisture of the burning (source) cell.
    """
    g = table.g
    gx, gy = grad if grad is not None else terrain_gradient(elevation, cell_size_m)
    tan_s = np.minimum(np.hypot(gx, gy), g["slope_tan_cap"])
    phi_s = g["slope_k"] * tan_s ** g["slope_p"]
    norm = np.maximum(np.hypot(gx, gy), 1e-12)
    sx, sy = gx / norm * phi_s, gy / norm * phi_s

    u_mid = wind_speed * table.wind_adj[fuel]
    phi_w = g["wind_a"] * u_mid ** g["wind_b"]
    to = np.deg2rad((wind_from + 180.0) % 360.0)
    wx, wy = np.sin(to) * phi_w, np.cos(to) * phi_w

    vx, vy = wx + sx, wy + sy
    phi = np.hypot(vx, vy)
    head = np.stack([vx, vy])  # (east, north), may be zero

    u_eff = (phi / g["wind_a"]) ** (1.0 / g["wind_b"]) * MS_TO_MPH
    lb = 0.936 * np.exp(0.2566 * u_eff) + 0.461 * np.exp(-0.1548 * u_eff) - 0.397
    lb = np.clip(lb, 1.0, g["lb_cap"])
    ecc = np.sqrt(np.maximum(lb**2 - 1.0, 0.0)) / lb

    r_head = table.r0[fuel] * (1.0 + phi) * moisture_damping(moisture, table.m_ext[fuel])
    r_head = np.minimum(r_head, g["ros_max_m_min"])

    unit = direction_vectors()
    safe = np.maximum(phi, 1e-12)
    cos_t = (head[0][None] * unit[:, 0, None, None] + head[1][None] * unit[:, 1, None, None]) / safe
    cos_t = np.where(phi > 1e-12, cos_t, 0.0)
    out = r_head * (1.0 - ecc) / (1.0 - ecc * cos_t)
    out[:, fuel == 0] = 0.0
    return out
