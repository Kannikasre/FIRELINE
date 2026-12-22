"""Physics prior: an ensemble of fires from the known ignition to cutoff + horizon.

Members differ in the wind history (offset by the estimate's own uncertainty), spread rate, burn duration and, for the
forecast part, whether and when the wind shifts. Nothing here reads the truth or any packet except through `WindEstimate`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np

from fireline.core.config import ROOT
from fireline.sim.core_env import load_core_env
from fireline.sim.engine import SimParams, Simulation

from .wind import WindEstimate

IGNITION = (31, 31)


@dataclass
class PriorConfig:
    members: int = 200
    groups: int = 20
    horizon: int = 6
    dir_floor: float = 6.0          # deg, minimum 1-sigma wind-direction uncertainty
    speed_cv: float = 0.08
    k_sigma: float = 0.12
    burn_choices: tuple[int, ...] = (5, 6, 7)
    shift_mode: str = "hazard"      # none | hazard | timing
    shift_hazard: float = 2 / 72    # per step: CAL01 has two shifts in 72 steps
    shift_mag: tuple[float, float] = (90.0, 180.0)
    timing_prior: tuple[tuple[float, float], ...] = ((22.0, 3.0), (46.0, 3.0))   # CAL01-informed (in-sample on CAL01)
    wind_tracking: bool = True      # False = ablation: freeze the wind at its first estimate (no shift handling)
    seed: int = 0
    ignition: tuple[int, int] = IGNITION          # (row, col) of the known ignition; uploaded scenarios supply their own


@dataclass
class Ensemble:
    arrival: np.ndarray             # (M, 64, 64) int16, ignition step or -1
    dur: np.ndarray                 # (M,) burn steps
    group: np.ndarray               # (M,)
    cutoff: int
    horizon: int
    info: dict = field(default_factory=dict)

    @property
    def M(self) -> int:
        return self.arrival.shape[0]

    def state_at(self, t: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """(M, O) state code at event time t[o] in cell (rows[o], cols[o]): 0 unaffected, 1 burning, 2 burnt-out."""
        a = self.arrival[:, rows, cols].astype(np.int32)
        d = self.dur[:, None]
        tt = t[None, :]
        out = np.zeros(a.shape, dtype=np.int8)
        hit = (a >= 0) & (a <= tt)
        out[hit & (tt - a < d)] = 1
        out[hit & (tt - a >= d)] = 2
        return out

    def affected(self, t: int) -> np.ndarray:
        return (self.arrival >= 0) & (self.arrival <= t)

    def burning(self, t: int) -> np.ndarray:
        a = self.arrival
        return (a >= 0) & (a <= t) & (t - a < self.dur[:, None, None])

    def new_affected(self, h: int) -> np.ndarray:
        c = self.cutoff
        return (self.arrival > c) & (self.arrival <= c + h)


def base_params() -> SimParams:
    f = ROOT / "models" / "core_sim_params.json"
    return SimParams(**json.loads(f.read_text())) if f.exists() else SimParams()


def build_prior(est: WindEstimate, cfg: PriorConfig | None = None, base: SimParams | None = None) -> Ensemble:
    cfg = cfg or PriorConfig()
    base = base or base_params()
    env = load_core_env()
    rng = np.random.default_rng([cfg.seed, est.cutoff, 17])
    c, H, G = est.cutoff, cfg.horizon, cfg.groups
    per = cfg.members // G
    deg = est.deg if cfg.wind_tracking else np.full_like(est.deg, np.median(est.deg[:6]))
    spd = est.speed if cfg.wind_tracking else np.full_like(est.speed, np.median(est.speed[:6]))
    sd = np.maximum(est.deg_sd, cfg.dir_floor)

    # which groups see a wind shift during the forecast, and when
    shifts = []
    for g in range(G):
        s = None
        if cfg.shift_mode == "hazard":
            if rng.random() < 1 - (1 - cfg.shift_hazard) ** H:
                s = (int(rng.integers(c + 1, c + H + 1)), float(rng.uniform(*cfg.shift_mag) * rng.choice([-1, 1])))
        elif cfg.shift_mode == "timing":
            from math import erf, sqrt

            def cdf(x: float, mu: float, sg: float) -> float:
                return 0.5 * (1 + erf((x - mu) / (sg * sqrt(2))))
            for mu, sg in cfg.timing_prior:
                already = cdf(c, mu, sg)
                seen = any(abs(h["detected_at_event_step"] - mu) <= 8 for h in _recent_detections(est))
                if seen or already > 0.999:
                    continue
                p = (cdf(c + H, mu, sg) - already) / max(1 - already, 1e-6)
                if rng.random() < p:
                    t0 = rng.normal(mu, sg)
                    s = (int(np.clip(round(t0), c + 1, c + H)), float(rng.uniform(*cfg.shift_mag) * rng.choice([-1, 1])))
        shifts.append(s)

    arrivals, durs, groups = [], [], []
    for g in range(G):
        z, z2, z3 = rng.standard_normal(3)
        p = replace(base, rate_scale=float(base.rate_scale * np.exp(cfg.k_sigma * z3)), burn_steps=int(rng.choice(cfg.burn_choices)))
        sim = Simulation(env, p, per, seed=int(rng.integers(1 << 30)))
        sim.ignite([cfg.ignition])
        for t in range(c + H):
            if t < len(deg):
                d_t, u_t = deg[t] + z * sd[t], spd[t] * np.exp(cfg.speed_cv * z2)
            else:
                d_t, u_t = deg[-1] + z * sd[-1], spd[-1] * np.exp(cfg.speed_cv * z2)
                if shifts[g] and t + 1 >= shifts[g][0]:
                    d_t = (deg[-1] + shifts[g][1]) % 360
            sim.step(float(u_t), float(d_t % 360))
        arrivals.append(sim.arrival.copy())
        durs.append(np.full(per, p.burn_steps))
        groups.append(np.full(per, g))
    return Ensemble(np.concatenate(arrivals), np.concatenate(durs), np.concatenate(groups), c, H,
                    {"shifted_groups": int(sum(s is not None for s in shifts)), "groups": G, "shift_mode": cfg.shift_mode})


def _recent_detections(est: WindEstimate) -> list[dict]:
    from .wind import detect_shifts
    return detect_shifts(est)
