"""Evaluation jobs (picklable specs run in worker processes) and paired statistics."""
from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from scipy import stats

from fireline.agents.units import load_types
from fireline.eval.episode import load_objective, make_synthetic_scenario, run_episode
from fireline.optim.risk import PhysicsRisk
from fireline.optim.strategies import (
    GreedyNearest,
    NoResponse,
    PredictiveContainment,
    StaticRandom,
    Strategy,
    ThreatHungarian,
)
from fireline.sim.events import Event, Gust, MoistureDrop, WindRamp, WindShift

STRATEGY_KEYS = {
    "S0": "S0 no response",
    "S1": "S1 greedy nearest (baseline)",
    "S2": "S2 static random",
    "S3": "S3 threat+Hungarian, no risk",
    "S3p": "S3 threat+Hungarian, physics risk",
    "S4": "S4 predictive MPC, no risk",
    "S4p": "S4 predictive MPC, physics risk (main method)",
    "S3p_nb": "S3 physics risk, no firebreaks",
    "S4p_nb": "S4 physics risk, no firebreaks",
}
REFERENCE_FLEET = {"crew": 2, "engine": 1, "dozer": 1, "helicopter": 1}


def make_strategy(key: str, seed: int) -> tuple[Strategy, PhysicsRisk | None]:
    risk = PhysicsRisk() if key.endswith(("p", "p_nb")) else None
    table: dict[str, Strategy] = {
        "S0": NoResponse(), "S1": GreedyNearest(), "S2": StaticRandom(seed=seed),
        "S3": ThreatHungarian(), "S3p": ThreatHungarian(),
        "S4": PredictiveContainment(), "S4p": PredictiveContainment(),
        "S3p_nb": ThreatHungarian(breaks=False), "S4p_nb": PredictiveContainment(breaks=False),
    }
    return table[key], risk


def random_fleet(seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed * 7 + 1)
    comp = {"crew": int(rng.integers(1, 4)), "engine": int(rng.integers(0, 3)),
            "dozer": int(rng.integers(0, 3)), "helicopter": int(rng.integers(0, 2))}
    if sum(comp.values()) < 3:
        comp["crew"] += 3 - sum(comp.values())
    return comp


def scripted_events(name: str | None, wind_from: float, wind_speed: float) -> list[Event]:
    if name is None:
        return []
    return {
        "wind_shift": [WindShift(12, (wind_from + 120.0) % 360.0, 3)],
        "wind_ramp": [WindRamp(12, wind_speed * 1.8, 6)],
        "moisture_drop": [MoistureDrop(10, 12.0)],
        "gust": [Gust(12, 6, 6.0)],
    }[name]


def scale_types(scale: dict[str, float]) -> dict:
    types = load_types()[0]
    out = {}
    for n, t in types.items():
        out[n] = dataclasses.replace(
            t, speed=t.speed * scale.get("speed", 1.0),
            capacity=max(1, round(t.capacity * scale.get("capacity", 1.0))),
            cooldown=t.cooldown + int(scale.get("cooldown_add", 0)),
        )
    return out


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    s = job["scn"]
    base = make_synthetic_scenario(s["seed"], s["composition"], wind=tuple(s["wind"]),
                                   rh=tuple(s["rh"]), n_ignitions=s["n_ign"])
    ws, wd, *_ = base.env.weather.at(0)
    scn = make_synthetic_scenario(s["seed"], s["composition"], wind=tuple(s["wind"]),
                                  rh=tuple(s["rh"]), n_ignitions=s["n_ign"],
                                  events=scripted_events(s.get("event"), wd, ws))
    strat, risk = make_strategy(job["strategy"], s["seed"])
    weights = {**load_objective(), **job.get("weights", {})}
    r = run_episode(scn, strat, seed=s["seed"], risk=risk, weights=weights,
                    types=scale_types(job.get("scale", {})))
    r.update({"group": job["group"], "setting": job.get("setting", ""), "key": job["strategy"],
              "event": s.get("event"), "scn_seed": s["seed"]})
    return r


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """a - b (lower is better). Wilcoxon signed-rank, rank-biserial r, Cohen's dz, W/T/L."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = d[d != 0]
    if len(nz) >= 1:
        p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 1 else 1.0
        ranks = stats.rankdata(np.abs(nz))
        r = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    else:
        p, r = 1.0, 0.0
    lo, hi = bootstrap_ci(d)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "median_diff": float(np.median(d)),
            "p_wilcoxon": p, "rank_biserial": r, "cohen_dz": float(d.mean() / sd) if sd > 0 else 0.0,
            "wins": int((d < 0).sum()), "ties": int((d == 0).sum()), "losses": int((d > 0).sum())}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]
