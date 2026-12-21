"""First paired comparison of strategies on SYNTHETIC scenarios (not the Phase 5 evaluation)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fireline.eval.episode import make_synthetic_scenario, run_episode  # noqa: E402
from fireline.optim.risk import PhysicsRisk  # noqa: E402
from fireline.optim.strategies import (  # noqa: E402
    GreedyNearest, NoResponse, PredictiveContainment, StaticRandom, ThreatHungarian,
)

COMP = {"crew": 2, "engine": 1, "dozer": 1, "helicopter": 1}
KPIS = ("burned_ha", "containment_min", "water_used", "travel_m", "value_burned")
N = 12


def boot_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    entries = {
        "S0_no_response": lambda: (NoResponse(), None),
        "S1_greedy_nearest": lambda: (GreedyNearest(), None),
        "S2_static_random": lambda: (StaticRandom(seed=0), None),
        "S3_threat_hungarian": lambda: (ThreatHungarian(), None),
        "S3_threat_hungarian+physics_risk": lambda: (ThreatHungarian(), PhysicsRisk()),
        "S4_predictive_mpc": lambda: (PredictiveContainment(), None),
    }
    rows: dict[str, list[dict]] = {k: [] for k in entries}
    for sd in range(1, N + 1):
        scn = make_synthetic_scenario(sd, composition=COMP, wind=(7, 12), rh=(10, 20), n_ignitions=3)
        for name, make in entries.items():
            strat, risk = make()
            r = run_episode(scn, strat, seed=0, risk=risk)
            rows[name].append({k: r[k] for k in (*KPIS, "contained", "safety_violations", "decision_ms_max")})
        print("scenario", sd, "done", flush=True)
    summary: dict[str, dict] = {}
    base = {k: np.array([r[k] for r in rows["S1_greedy_nearest"]], dtype=float) for k in KPIS}
    for name, rs in rows.items():
        s: dict = {"contained_rate": float(np.mean([r["contained"] for r in rs])),
                   "safety_violations": int(sum(r["safety_violations"] for r in rs)),
                   "decision_ms_max": float(max(r["decision_ms_max"] for r in rs))}
        for k in KPIS:
            x = np.array([r[k] for r in rs], dtype=float)
            d = x - base[k]
            lo, hi = boot_ci(d)
            s[k] = {"mean": float(x.mean()), "diff_vs_S1_mean": float(d.mean()), "diff_ci95": [lo, hi],
                    "wins": int((d < 0).sum()), "ties": int((d == 0).sum()), "losses": int((d > 0).sum())}
        summary[name] = s
    out = {"label": "SYNTHETIC terrain and scenarios; smoke test only; uncalibrated fuels",
           "scenarios": N, "fleet": COMP, "per_strategy": summary, "per_scenario": rows}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "phase4_smoke.json").write_text(json.dumps(out, indent=1))
    print(f"{'strategy':36s} {'burned_ha':>10s} {'diff vs S1 [95% CI]':>26s} {'W/T/L':>8s} {'cont_min':>9s} {'water':>7s} {'travel_km':>9s}")
    for name, s in summary.items():
        b = s["burned_ha"]
        print(f"{name:36s} {b['mean']:10.1f} {b['diff_vs_S1_mean']:+8.1f} [{b['diff_ci95'][0]:+6.1f},{b['diff_ci95'][1]:+6.1f}] "
              f"{b['wins']}/{b['ties']}/{b['losses']:<3d} {s['containment_min']['mean']:9.0f} {s['water_used']['mean']:7.0f} {s['travel_m']['mean'] / 1000:9.1f}")


if __name__ == "__main__":
    main()
