"""Stochastic cellular-automaton fire spread on the 64x64 grid (100 m cells, 10-minute steps).

Per step, every unburned burnable cell is ignited with probability 1 - prod_over_burning_neighbours(1 - p_edge), where
p_edge comes from a per-neighbour ignition model (learned logistic, parametric physics, or gradient boosting).
p_edge is scaled by a hazard multiplier k: p' = 1 - (1 - p)^k (k=1 reproduces the training data's 10-minute step).

State is kept as ARRIVAL STEPS (ignition step per cell per ensemble member, -1 = never): burning at step t means
arrival <= t < arrival + burn_steps and not extinguished; affected means arrival <= t.
Random draws for step t come from default_rng([seed, t]), so two runs that differ only in suppression see the same
random numbers (common random numbers for fair strategy comparison).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from fireline.core.config import ROOT
from fireline.ml.ignition_models import DT_MIN, BaseModel, LogisticIgnition, PhysicsIgnition

from .core_env import CELL_M, Env

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]  # (d_row, d_col) of target relative to source
MAX_BURN_STEPS = 12


@lru_cache(maxsize=4)
def load_model(kind: str) -> BaseModel:
    d = ROOT / "models"
    if kind == "logistic":
        return LogisticIgnition.from_json((d / "core_logistic.json").read_text())
    if kind == "physics":
        return PhysicsIgnition.from_json((d / "core_physics.json").read_text())
    if kind == "hgb":
        return pickle.loads((d / "core_hgb.pkl").read_bytes())
    raise ValueError(kind)


@dataclass
class SimParams:
    model: str = "logistic"          # logistic | physics | hgb  (per-neighbour ignition model)
    rate_scale: float = 1.0          # hazard multiplier k
    burn_steps: int = 8              # burning duration (steps), <= 12 per the data
    burn_fuel_slope: float = 0.0     # extra steps per unit fuel density (0 = same for all cells)
    rows_north: bool = True          # True: row index increases northward (y_m = north)
    wind_is_from: bool = True        # True: wind_deg is the bearing the wind blows FROM (compass)
    elliptical: bool = False         # physics model only: use head-wind speed and an ellipse instead of the fitted component form
    ellipse_gain: float = 1.0        # 0 = circle, 1 = textbook (Anderson) length-to-breadth ratio; scales the elongation


@dataclass
class Wind:
    """Per-step weather schedule (index = step). Shorter arrays are padded with their last value."""
    speed: np.ndarray                # m/s
    deg: np.ndarray                  # compass bearing, see SimParams.wind_is_from
    moisture_delta: np.ndarray | None = None

    def at(self, t: int) -> tuple[float, float, float]:
        def pick(a: np.ndarray | None) -> float:
            return 0.0 if a is None else float(a[min(t, len(a) - 1)])
        return pick(self.speed), pick(self.deg), pick(self.moisture_delta)

    @staticmethod
    def constant(speed: float, deg: float, steps: int = 200) -> Wind:
        return Wind(np.full(steps, speed), np.full(steps, deg))


def apply_events(wind: Wind, events: list[dict]) -> Wind:
    """Scripted events: {'step', 'type': 'wind_shift'|'wind_ramp'|'gust'|'moisture_drop', ...}."""
    sp, dg = wind.speed.astype(float).copy(), wind.deg.astype(float).copy()
    md = np.zeros_like(sp) if wind.moisture_delta is None else wind.moisture_delta.astype(float).copy()
    for e in sorted(events, key=lambda e: e["step"]):
        s = int(e["step"])
        if e["type"] == "wind_shift":
            dg[s:] = float(e["deg"])
        elif e["type"] == "wind_ramp":
            n = int(e.get("steps", 6))
            ramp = np.linspace(dg[s], float(e["deg"]), n)
            dg[s:s + n] = ramp
            dg[s + n:] = float(e["deg"])
        elif e["type"] == "gust":
            sp[s:s + int(e.get("steps", 3))] *= float(e.get("factor", 1.8))
        elif e["type"] == "moisture_drop":
            md[s:] -= float(e.get("delta", 0.08))
    return Wind(sp, dg, md)


def _bearing(dr: int, dc: int, rows_north: bool) -> float:
    north = dr if rows_north else -dr
    return float(np.arctan2(dc, north))  # radians clockwise from north


def edge_features(env: Env, k: int, wind_speed: float, wind_deg: float, moist_delta: float, p: SimParams) -> np.ndarray:
    """(n_cells, 5) feature rows for direction k, indexed by TARGET cell (source = target - (dr, dc))."""
    dr, dc = DIRS[k]
    R, C = env.shape
    dist = CELL_M * np.hypot(dr, dc)
    z_src = np.full((R, C), np.nan)
    rs, cs = slice(max(dr, 0), R + min(dr, 0)), slice(max(dc, 0), C + min(dc, 0))      # targets with an in-bounds source
    rt, ct = slice(max(-dr, 0), R + min(-dr, 0)), slice(max(-dc, 0), C + min(-dc, 0))  # those sources
    z_src[rs, cs] = env.elevation[rt, ct]
    slope = np.degrees(np.arctan2(env.elevation - z_src, dist))
    toward = np.radians((wind_deg + 180.0) % 360.0 if p.wind_is_from else wind_deg)
    along = wind_speed * np.cos(toward - _bearing(dr, dc, p.rows_north))
    moist = np.clip(env.fuel_moisture + moist_delta, 0.02, 0.5)
    return np.column_stack([env.fuel_density.ravel(), moist.ravel(), np.nan_to_num(slope).ravel(),
                            np.full(R * C, along), np.full(R * C, dist)])


MIDFLAME = 0.4   # 10 m wind -> mid-flame wind reduction (typical open-fuel value; fixed, not fitted)


def _elliptical_rate(m: PhysicsIgnition, X: np.ndarray, U: float, psi: float, gain: float = 1.0) -> np.ndarray:
    """Rothermel-style head-wind form with an elliptical fire shape.
    Length-to-breadth ratio: Anderson (1983) with mid-flame wind in mph, elongation scaled by `gain`."""
    fuel, moist, slope = X[:, 0], X[:, 1], X[:, 2]
    u_mph = U * 2.237 * MIDFLAME
    lb = 1.0 + gain * (0.936 * np.exp(0.2566 * u_mph) + 0.461 * np.exp(-0.1548 * u_mph) - 1.397)
    eps = np.sqrt(max(lb * lb - 1.0, 0.0)) / lb
    wind_term = (1.0 + m.kw * U) * (1.0 - eps) / (1.0 - eps * np.cos(psi))
    drive = np.maximum(m.floor, wind_term + m.ks * np.tan(np.radians(slope)))
    return m.R0 * np.power(np.clip(fuel, 1e-3, 1.0), m.a) * np.clip(1.0 - moist / m.mx, 0.0, None) * drive


class EdgeCache:
    """p_edge[k] for the current weather; recomputed only when the (rounded) weather changes."""

    def __init__(self, env: Env, params: SimParams) -> None:
        self.env, self.p = env, params
        self.model = load_model(params.model)
        self._key: tuple | None = None
        self._val: np.ndarray | None = None

    def get(self, speed: float, deg: float, md: float) -> np.ndarray:
        key = (round(speed, 1), round(deg), round(md, 3))
        if key == self._key and self._val is not None:
            return self._val
        R, C = self.env.shape
        P = np.zeros((8, R, C))
        for k in range(8):
            X = edge_features(self.env, k, key[0], key[1], key[2], self.p)
            if self.p.elliptical and isinstance(self.model, PhysicsIgnition):
                toward = np.radians((key[1] + 180.0) % 360.0 if self.p.wind_is_from else key[1])
                dr, dc = DIRS[k]
                psi = toward - _bearing(dr, dc, self.p.rows_north)
                rate = _elliptical_rate(self.model, X, key[0], psi, self.p.ellipse_gain)
                p = 1.0 - np.exp(-rate * DT_MIN / X[:, 4])
            else:
                p = self.model.proba(X)
            P[k] = p.reshape(R, C)
            dr, dc = DIRS[k]  # no source outside the grid
            if dr == 1:
                P[k][0, :] = 0
            if dr == -1:
                P[k][-1, :] = 0
            if dc == 1:
                P[k][:, 0] = 0
            if dc == -1:
                P[k][:, -1] = 0
        if self.p.rate_scale != 1.0:
            P = 1.0 - np.power(1.0 - np.clip(P, 0, 1 - 1e-9), self.p.rate_scale)
        P = np.where(self.env.burnable[None], P, 0.0)
        self._key, self._val = key, P
        return P


def _shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[..., r, c] = a[..., r - dr, c - dc] (zero outside)."""
    out = np.zeros_like(a)
    R, C = a.shape[-2:]
    out[..., max(dr, 0):R + min(dr, 0), max(dc, 0):C + min(dc, 0)] = a[..., max(-dr, 0):R + min(-dr, 0), max(-dc, 0):C + min(-dc, 0)]
    return out


class Simulation:
    """Ensemble of M independent fires. step() advances all members by one 10-minute step."""

    def __init__(self, env: Env, params: SimParams | None = None, n_members: int = 1, seed: int = 0) -> None:
        self.env, self.params, self.M, self.seed = env, params or SimParams(), n_members, seed
        R, C = env.shape
        self.arrival = np.full((n_members, R, C), -1, dtype=np.int16)
        self.out = np.zeros((n_members, R, C), dtype=bool)          # extinguished by suppression
        self.blocked = np.zeros((n_members, R, C), dtype=bool)      # treated cells cannot ignite
        self.t = 0
        d = self.params.burn_steps + self.params.burn_fuel_slope * (env.fuel_density - 0.5)
        self.duration = np.clip(np.rint(d), 1, MAX_BURN_STEPS).astype(np.int16)
        self.edges = EdgeCache(env, self.params)

    def ignite(self, cells: list[tuple[int, int]]) -> None:
        for r, c in cells:
            if self.env.burnable[r, c]:
                self.arrival[:, r, c] = self.t

    def burning(self, t: int | None = None) -> np.ndarray:
        t = self.t if t is None else t
        a = self.arrival
        return (a >= 0) & (a <= t) & (t - a < self.duration) & ~self.out

    def affected(self, t: int | None = None) -> np.ndarray:
        t = self.t if t is None else t
        return (self.arrival >= 0) & (self.arrival <= t)

    def treat(self, mask: np.ndarray) -> None:
        """Wet-line / firebreak: mask (R,C) or (M,R,C). Burning cells there are put out; untreated fuel there cannot ignite."""
        m = np.broadcast_to(mask, self.arrival.shape)
        self.out |= m & self.burning()
        self.blocked |= m

    def step(self, wind_speed: float, wind_deg: float, moist_delta: float = 0.0) -> None:
        P = self.edges.get(wind_speed, wind_deg, moist_delta)
        burning = self.burning()
        fail = np.ones(self.arrival.shape)
        for k, (dr, dc) in enumerate(DIRS):
            fail *= 1.0 - P[k] * _shift(burning, dr, dc)
        u = np.random.default_rng([self.seed, self.t + 1]).random(self.arrival.shape)
        new = (u < 1.0 - fail) & (self.arrival < 0) & self.env.burnable[None] & ~self.blocked
        self.t += 1
        self.arrival[new] = self.t


@dataclass
class Result:
    arrival: np.ndarray                 # (M, R, C) ignition step, -1 never
    steps: int
    params: SimParams
    meta: dict = field(default_factory=dict)

    def affected(self, t: int) -> np.ndarray:
        return (self.arrival >= 0) & (self.arrival <= t)

    def burning(self, t: int, duration: np.ndarray | int) -> np.ndarray:
        return (self.arrival >= 0) & (self.arrival <= t) & (t - self.arrival < duration)

    def prob_affected(self, t: int) -> np.ndarray:
        return self.affected(t).mean(0)


def simulate(env: Env, ignitions: list[tuple[int, int]], wind: Wind, steps: int, params: SimParams | None = None,
             n_members: int = 1, seed: int = 0) -> tuple[Simulation, Result]:
    sim = Simulation(env, params, n_members, seed)
    sim.ignite(ignitions)
    for t in range(steps):
        sim.step(*wind.at(t))
    return sim, Result(sim.arrival.copy(), steps, sim.params)


def params_to_json(p: SimParams) -> str:
    return json.dumps(p.__dict__, indent=1)
