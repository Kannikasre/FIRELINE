"""BLACKOUT-mode decision study: what a planner does when it only has the estimator's output, scored by model-based counterfactual.

For each CAL01 checkpoint c and each of 20 random fleet draws, every strategy makes ONE dispatch decision from what it is told at c:
  B0 no response            B1 greedy nearest on raw sensor hot-spots       B2 greedy nearest on the estimated state (p > 0.5)
  B3 uncertainty-aware S4: predictive containment on the estimator's probabilities (units keep away from p_burning >= 0.1)
  B3t S4 on the estimated state thresholded at 0.5 (ablation: same planner, no uncertainty)
  B4 oracle: S4 told the true state
The dispatch is then executed for 12 steps against an ensemble of 50 futures started from the TRUE state at c, under the hindsight wind
(reference estimate from all packets; no true wind exists). Outcomes are ensemble expectations of a model, not measured outcomes: CAL01
has one realised fire and it cannot be re-run with suppression. Estimated states are the held-out (leave-one-checkpoint-out) predictions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from blackout import obs
from blackout.evaluate import truth_frame
from blackout.prior import base_params
from blackout.wind import estimate_wind
from fireline.agents.core_fleet import FireView, make_fleet
from fireline.agents.units import build_units, load_types
from fireline.core.config import ROOT
from fireline.eval.core_episode import edges_for
from fireline.eval.core_suite import OUT
from fireline.optim.core_planning import (
    GreedyNearest,
    PredictiveContainment,
    Situation,
    Strategy,
    build_forecast,
)
from fireline.sim.core_env import load_core_env

CHECKPOINTS = (18, 30, 42, 54, 66)
HORIZON = 12
TRUTH_MEMBERS = 50
DRAWS = 20


def grid(df: pd.DataFrame, c: int, col: str) -> np.ndarray:
    g = df[df.cutoff_step == c].sort_values("cell_id")[col].to_numpy()
    return g.reshape(64, 64)


@dataclass
class Info:
    p_burning: np.ndarray
    p_affected: np.ndarray
    buffer: float


def value_map(seed: int = 7) -> np.ndarray:
    env = load_core_env()
    rng = np.random.default_rng(seed)
    rr, cc = np.indices(env.shape)
    v = np.where(env.burnable, 1.0, 0.0)
    for _ in range(3):
        r, c = rng.integers(8, 56, size=2)
        v = v + 5.0 * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 4.0**2)) * env.burnable
    return v


def raw_sensor_info(scenario: str, c: int) -> Info:
    """Hot-spots straight from the packets: a cell is 'burning' if a reading from the last 2 steps is >= 0.5; 'affected' if ever."""
    d = obs.available_thermal(scenario, c)
    v = d.thermal_value.to_numpy()
    v = np.where(d.thermal_unit.to_numpy() == "pct", v / 100.0, v)
    hot = d[(v >= 0.5)]
    burning, affected = np.zeros(64 * 64), np.zeros(64 * 64)
    idx = hot.cell_id.str[1:].astype(int).to_numpy()
    affected[idx] = 1.0
    recent = hot.event_step.to_numpy() >= c - 2
    burning[idx[recent]] = 1.0
    return Info(burning.reshape(64, 64), affected.reshape(64, 64), 0.5)


def true_info(c: int) -> Info:
    t = truth_frame()
    return Info(grid(t, c, "burning_now").astype(float), grid(t, c, "affected_now").astype(float), 0.5)


def estimated_info(pred: pd.DataFrame, c: int, thresholded: bool) -> Info:
    b, a = grid(pred, c, "p_burning_now"), grid(pred, c, "p_affected_now")
    if thresholded:
        return Info((b > 0.5).astype(float), (np.maximum(a, b) > 0.5).astype(float), 0.5)
    return Info(b, np.maximum(a, b), 0.10)


def fleet_draw(c: int, k: int, info: Info) -> tuple[dict[str, int], tuple[int, int]]:
    rng = np.random.default_rng([c, k, 4])
    env = load_core_env()
    comp = {"crew": int(rng.integers(1, 4)), "engine": int(rng.integers(1, 3)), "dozer": int(rng.integers(0, 3)), "helicopter": int(rng.integers(0, 2))}
    fire = np.argwhere(info.p_affected >= 0.5)
    ctr = fire.mean(0) if len(fire) else np.array([32.0, 32.0])
    cand = np.argwhere(env.burnable & (info.p_affected < 0.2))
    if len(cand) == 0:
        cand = np.argwhere(env.burnable & (info.p_affected <= np.quantile(info.p_affected[env.burnable], 0.2)))
    dist = np.hypot(cand[:, 0] - ctr[0], cand[:, 1] - ctr[1])
    ok = cand[(dist > 14) & (dist < 30)]
    if len(ok) == 0:
        ok = cand[np.argsort(-dist)[:50]]
    r = ok[rng.integers(len(ok))]
    return comp, (int(r[0]), int(r[1]))


def make_situation(info: Info, c: int, wind: tuple[float, float], seed: int) -> Situation:
    env, params = load_core_env(), base_params()
    return Situation(env, c, wind, info.p_burning, info.p_affected, np.zeros(env.shape, bool), value_map(), params, edges_for(env, params),
                     seed, unit_buffer_p=info.buffer)


def score_dispatch(assign_fn, comp: dict, depot: tuple[int, int], truth: Info, c: int, ref, seed: int) -> dict:
    """Execute a dispatch against TRUTH_MEMBERS futures from the true state. assign_fn(fleet, view) -> assignments or None for no response."""
    env, _params = load_core_env(), base_params()
    value = value_map()
    wind_now = (float(ref.speed[c]), float(ref.deg[c]))
    tsit = make_situation(truth, c, wind_now, seed)
    fc = build_forecast(tsit, TRUTH_MEMBERS, hedge=False, seed=seed + 999, steps=HORIZON)
    last = len(ref.speed) - 1
    fc.winds = [[(float(ref.speed[min(c + h, last)]), float(ref.deg[min(c + h, last)])) for h in range(HORIZON)]]
    units = build_units(comp, [depot], load_types()[0]) if assign_fn is not None else []
    fleet = make_fleet(env, units, depot, log=False)
    view = FireView(env)

    def sync() -> None:
        b, a = fc.consensus()
        view.set(b, a, fc.sims[0].blocked[0])

    sync()
    if units:
        plan = assign_fn(fleet, view)          # planned (and travel times computed) from the planner's beliefs only
        fleet.prepare(view)                    # execution happens in the real fire: paths avoid cells that are really burning
        fleet.assign(plan, view)
    for _ in range(HORIZON):
        sync()
        if units:
            fleet.step(view)
            fc.treat(view.take())
        fc.step()
        sync()
        if units:
            fleet.check_safety(view)
    return {"new_cells": float(np.concatenate([s.affected() for s in fc.sims]).__and__(~fc.base_affected[None]).sum((1, 2)).mean()),
            "new_value": fc.expected_new_value(value), "active_at_end": fc.expected_active(), "safety_violations": fleet.violations,
            "actions": fleet.actions(), "travel_m": fleet.travel_m()}


def strategies() -> dict[str, tuple[Strategy | None, str]]:
    return {
        "B0 no response": (None, "none"),
        "B1 greedy, raw sensors": (GreedyNearest(), "raw"),
        "B2 greedy, estimated state": (GreedyNearest(), "est_thresh"),
        "B3t predictive, estimate thresholded": (PredictiveContainment(name="B3t"), "est_thresh"),
        "B3 uncertainty-aware predictive": (PredictiveContainment(name="B3"), "est"),
        "B4 oracle (true state)": (PredictiveContainment(name="B4"), "truth"),
    }


def run_decisions(pred: pd.DataFrame, scenario: str = "CAL01", checkpoints: tuple[int, ...] | None = None) -> list[dict]:
    ref = estimate_wind(scenario, 71)
    rows = []
    for c in checkpoints or CHECKPOINTS:
        est_now = estimate_wind(scenario, c)
        wind_est = (float(est_now.speed[c]), float(est_now.deg[c]))
        wind_ref = (float(ref.speed[c]), float(ref.deg[c]))
        infos = {"raw": raw_sensor_info(scenario, c), "est_thresh": estimated_info(pred, c, True), "est": estimated_info(pred, c, False), "truth": true_info(c)}
        truth = infos["truth"]
        for k in range(DRAWS):
            comp, depot = fleet_draw(c, k, truth)
            seed = c * 1000 + k
            for name, (strat, src) in strategies().items():
                if strat is None:
                    fn = None
                else:
                    sit = make_situation(infos[src], c, wind_ref if src == "truth" else wind_est, seed)

                    def fn(fleet, view, strat=strat, sit=sit, seed=seed):
                        strat.reset()
                        strat.seed = seed
                        fleet.prepare(sit.view())
                        return strat.plan(sit, fleet, sit.view())
                r = score_dispatch(fn, comp, depot, truth, c, ref, seed)
                r.update(strategy=name, checkpoint=c, draw=k, n_units=sum(comp.values()))
                rows.append(r)
        print("checkpoint", c, "done", flush=True)
    return rows


def blind_plans() -> dict:
    """Dispatch plans for BLIND01/BLIND02 from the submission marginals. There is no truth for these scenarios, so the only numbers are
    ENSEMBLE EXPECTATIONS under the estimator's own beliefs (states sampled from its probabilities, continued with the last estimated
    wind). They are not measured outcomes and say nothing about how accurate the estimates are."""
    out: dict = {"note": "model expectations under the estimator's own beliefs; not measured outcomes", "plans": []}
    comp = load_types()[1]
    for sc in ("BLIND01", "BLIND02"):
        pred = pd.read_csv(ROOT / "submission" / "blackout_predictions.csv")
        pred = pred[pred.scenario_id == sc]
        for c in CHECKPOINTS:
            est = estimate_wind(sc, c)
            wind = (float(est.speed[c]), float(est.deg[c]))
            believed = estimated_info(pred, c, False)
            thresh = estimated_info(pred, c, True)
            believed_truth = Info(believed.p_burning, believed.p_affected, 0.5)
            _, depot = fleet_draw(c, 0, believed_truth)
            base = score_dispatch(None, comp, depot, believed_truth, c, est, c)
            rec = {"scenario": sc, "checkpoint": c, "depot": list(depot), "fleet": comp, "wind_used": {"speed": wind[0], "from_deg": wind[1]},
                   "expected_new_cells_no_response": base["new_cells"], "strategies": {}}
            for name, (strat, src) in strategies().items():
                if strat is None or src in ("raw", "truth"):
                    continue
                info = thresh if src == "est_thresh" else believed
                sit = make_situation(info, c, wind, c)
                captured: dict = {}

                def fn(fleet, view, strat=strat, sit=sit, captured=captured, c=c):
                    strat.reset()
                    strat.seed = c
                    fleet.prepare(sit.view())
                    plan = strat.plan(sit, fleet, sit.view())
                    captured["plan"] = plan
                    return plan
                r = score_dispatch(fn, comp, depot, believed_truth, c, est, c)
                rec["strategies"][name] = {"expected_new_cells": r["new_cells"], "expected_avoided_cells": base["new_cells"] - r["new_cells"],
                                           "expected_safety_violations": r["safety_violations"],
                                           "assignments": [{"unit": uid, "kind": a.kind, "target": list(a.cell) if a.cell else None, "reason": a.reason}
                                                           for uid, a in sorted(captured["plan"].items())]}
            out["plans"].append(rec)
        print(sc, "plans done", flush=True)
    return out


def _one_checkpoint(c: int) -> list[dict]:
    return run_decisions(pd.read_csv(ROOT / "submission" / "calibration_predictions.csv"), checkpoints=(c,))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.read_csv(ROOT / "submission" / "calibration_predictions.csv")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=len(CHECKPOINTS)) as ex:
        rows = [r for part in ex.map(_one_checkpoint, CHECKPOINTS) for r in part]
    (OUT / "blackout_decisions_cal01.json").write_text(json.dumps(rows))
    print(pd.DataFrame(rows).groupby("strategy")[["new_cells", "new_value", "safety_violations"]].mean())
    (OUT / "blind_plans.json").write_text(json.dumps(blind_plans(), indent=1))


def report() -> None:
    rows = pd.DataFrame(json.loads((OUT / "blackout_decisions_cal01.json").read_text()))
    from .core_report import boot_ci, paired
    names = list(rows.strategy.unique())
    w = rows.pivot_table(index=["checkpoint", "draw"], columns="strategy", values="new_cells")
    v = rows.pivot_table(index=["checkpoint", "draw"], columns="strategy", values="safety_violations")
    rep: dict = {"n_decisions": len(w), "per_strategy": {}, "paired_new_cells": [], "per_checkpoint": {}}
    for n in names:
        x = w[n].to_numpy()
        rep["per_strategy"][n] = {"new_cells_mean": float(x.mean()), "ci95": list(boot_ci(x)), "reduction_vs_no_response": float(w[names[0]].mean() - x.mean()),
                                  "reduction_pct": float(100 * (1 - x.mean() / w[names[0]].mean())), "safety_violations_mean": float(v[n].mean())}
    for a, b in [("B1 greedy, raw sensors", "B0 no response"), ("B2 greedy, estimated state", "B1 greedy, raw sensors"),
                 ("B3t predictive, estimate thresholded", "B2 greedy, estimated state"), ("B3 uncertainty-aware predictive", "B3t predictive, estimate thresholded"),
                 ("B3 uncertainty-aware predictive", "B2 greedy, estimated state"), ("B4 oracle (true state)", "B3 uncertainty-aware predictive"),
                 ("B4 oracle (true state)", "B2 greedy, estimated state")]:
        rep["paired_new_cells"].append({"a": a, "b": b, **paired(w[a].to_numpy(), w[b].to_numpy())})
    for c in CHECKPOINTS:
        sub = w.xs(c, level="checkpoint")
        rep["per_checkpoint"][str(c)] = {n: float(sub[n].mean()) for n in names}
    (OUT / "blackout_ops.json").write_text(json.dumps(rep, indent=1))
    for n, r in rep["per_strategy"].items():
        print(f"{n:42s} new cells {r['new_cells_mean']:.1f} {np.round(r['ci95'], 1)}  reduction {r['reduction_pct']:.2f}%  violations {r['safety_violations_mean']:.2f}")
    for r in rep["paired_new_cells"]:
        print(r["a"], "-", r["b"], f"{r['mean_diff']:.2f} {np.round(r['ci95'], 2)} p={r['p_wilcoxon']:.3g} W/T/L {r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    import sys
    report() if "report" in sys.argv else main()
