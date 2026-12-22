"""Calibrate the spread engine on CAL01 and validate with leave-one-checkpoint-out (LOCO).

Free parameters fitted: hazard multiplier k (rate_scale) and burning duration (burn_steps). Also compared, by CAL01 score:
the four wind-orientation hypotheses (compass from/toward x row axis north/south), and the engine variants.
Every simulation for checkpoint c uses only packets available by step c (wind_schedule enforces this).
Nothing here touches BLIND01 / BLIND02.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from fireline.core.config import ROOT
from fireline.data import service

from .core_env import load_core_env
from .engine import SimParams, Wind, simulate
from .wind_est import wind_schedule

CHECKPOINTS = [18, 30, 42, 54, 66]
IGNITION = (31, 31)
REPORT = ROOT / "reports" / "models" / "calibration_cal01.json"


def load_truth() -> dict[int, dict[str, np.ndarray]]:
    service.ensure_blackout_raw()
    t = pd.read_csv(service.RAW_BLACKOUT / "calibration_truth.csv")
    out = {}
    for c, g in t.groupby("cutoff_step"):
        g = g.assign(i=g.cell_id.str[1:].astype(int)).sort_values("i")
        out[int(c)] = {k: g[k].to_numpy().reshape(64, 64) for k in ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable")}
    return out


def forecast_at(c: int, params: SimParams, members: int, seed: int, wind: Wind | None = None) -> dict[str, np.ndarray]:
    """Ensemble prediction for checkpoint c using only packets available by c."""
    env = load_core_env()
    w = wind if wind is not None else wind_schedule("CAL01", c)[0]
    sim, res = simulate(env, [IGNITION], w, c, params, members, seed)
    return {"affected": res.affected(c).mean(0), "burning": sim.burning(c).mean(0)}


def scores(p: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> dict[str, float]:
    m = truth["burnable"] == 1
    out = {}
    for key, tk in (("affected", "affected_now"), ("burning", "burning_now")):
        y, q = truth[tk][m], np.clip(p[key][m], 0.01, 0.99)
        out[f"brier_{key}"] = float(brier_score_loss(y, q))
        out[f"logloss_{key}"] = float(log_loss(y, q))
        out[f"auc_{key}"] = float(roc_auc_score(y, q)) if 0 < y.sum() < len(y) else float("nan")
    out["expected_affected_cells"] = float(p["affected"][m].sum())
    out["true_affected_cells"] = float(truth["affected_now"][m].sum())
    out["expected_burning_cells"] = float(p["burning"][m].sum())
    out["true_burning_cells"] = float(truth["burning_now"][m].sum())
    return out


def objective(s: dict[str, float]) -> float:
    return s["brier_affected"] + s["brier_burning"]


def run(members_fit: int = 40, members_eval: int = 100) -> dict:
    t0 = time.time()
    truth = load_truth()
    winds = {c: wind_schedule("CAL01", c)[0] for c in CHECKPOINTS}
    base = SimParams()
    rep: dict = {"note": "All wind inputs use only packets with available_step <= checkpoint. CAL01 only; BLIND scenarios untouched."}

    # 1) wind orientation hypotheses at default k, d
    hyp = {}
    for wf, rn in itertools.product([True, False], [True, False]):
        p = replace(base, wind_is_from=wf, rows_north=rn)
        sc = [scores(forecast_at(c, p, members_fit, 7, winds[c]), truth[c]) for c in CHECKPOINTS]
        hyp[f"wind_{'from' if wf else 'toward'}__rows_{'north' if rn else 'south'}"] = {
            "mean_objective": float(np.mean([objective(s) for s in sc])), "mean_auc_affected": float(np.nanmean([s["auc_affected"] for s in sc])),
            "mean_logloss_affected": float(np.mean([s["logloss_affected"] for s in sc]))}
    rep["orientation_hypotheses"] = hyp
    best_h = min(hyp, key=lambda k: hyp[k]["mean_objective"])
    wf, rn = best_h.startswith("wind_from"), best_h.endswith("north")
    rep["orientation_selected"] = best_h
    base = replace(base, wind_is_from=wf, rows_north=rn)

    # 2) grid over (k, burn_steps): per-checkpoint objective table
    ks = [0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.6]
    ds = [4, 6, 8, 10, 12]
    table: dict[tuple[float, int], list[float]] = {}
    for k, d in itertools.product(ks, ds):
        p = replace(base, rate_scale=k, burn_steps=d)
        table[(k, d)] = [objective(scores(forecast_at(c, p, members_fit, 11, winds[c]), truth[c])) for c in CHECKPOINTS]
    rep["grid"] = [{"k": k, "burn_steps": d, "objective_by_checkpoint": v} for (k, d), v in table.items()]

    # 3) leave-one-checkpoint-out: fit on 4 checkpoints, evaluate the 5th with fresh random numbers and more members
    loco = []
    for i, c in enumerate(CHECKPOINTS):
        tr = [j for j in range(5) if j != i]
        (k, d) = min(table, key=lambda kd: np.mean([table[kd][j] for j in tr]))
        p = replace(base, rate_scale=k, burn_steps=d)
        s = scores(forecast_at(c, p, members_eval, 1000 + c, winds[c]), truth[c])
        loco.append({"heldout_checkpoint": c, "fitted_k": k, "fitted_burn_steps": d, **s})
    rep["loco_heldout"] = loco

    # 4) final parameters (fit on all five; reported in-sample, clearly labelled)
    (kf, df_) = min(table, key=lambda kd: np.mean(table[kd]))
    rep["final_params_fitted_on_all_5_checkpoints"] = {"rate_scale": kf, "burn_steps": df_, "wind_is_from": wf, "rows_north": rn}

    # 5) baselines on the same held-out protocol (parameters of the main model fitted without the held-out checkpoint)
    def heldout_variant(name: str, make_params, wind_fn=None) -> dict:
        out = []
        for i, c in enumerate(CHECKPOINTS):
            tr = [j for j in range(5) if j != i]
            (k, d) = min(table, key=lambda kd: np.mean([table[kd][j] for j in tr]))
            p = make_params(replace(base, rate_scale=k, burn_steps=d))
            w = wind_fn(winds[c]) if wind_fn else winds[c]
            out.append(scores(forecast_at(c, p, members_eval, 1000 + c, w), truth[c]))
        return {"mean": {k: float(np.nanmean([o[k] for o in out])) for k in out[0]}, "by_checkpoint": out}
    rep["baselines_heldout"] = {
        "learned_logistic_with_estimated_wind (main)": {"mean": {k: float(np.nanmean([o[k] for o in loco])) for k in scores_keys(loco)}},
        "learned_logistic_no_wind": heldout_variant("nowind", lambda p: p, lambda w: Wind(np.zeros_like(w.speed), w.deg)),
        "physics_elliptical_engine": heldout_variant("physics", lambda p: replace(p, model="physics", elliptical=True)),
        "physics_component_form": heldout_variant("physics_c", lambda p: replace(p, model="physics")),
        "gradient_boosting_engine": heldout_variant("hgb", lambda p: replace(p, model="hgb")),
    }
    clim = {}
    for i, c in enumerate(CHECKPOINTS):  # constant predictor: mean affected rate of the OTHER checkpoints is not comparable across time; use own-mean (an oracle-ish upper bound for a constant)
        m = truth[c]["burnable"] == 1
        q = np.full(truth[c]["burnable"].shape, truth[c]["affected_now"][m].mean())
        clim[c] = float(brier_score_loss(truth[c]["affected_now"][m], q[m]))
    rep["constant_predictor_brier_affected_oracle_mean"] = clim
    rep["lineage"] = {"seconds": round(time.time() - t0, 1), "members_fit": members_fit, "members_eval": members_eval,
                      "checkpoints": CHECKPOINTS, "ignition_cell": "C2015"}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=1))
    (ROOT / "models" / "core_sim_params.json").write_text(json.dumps(rep["final_params_fitted_on_all_5_checkpoints"], indent=1))
    return rep


def calibrate_physics_ellipse(members_fit: int = 40, members_eval: int = 100) -> dict:
    """Fit the elliptical physics engine's free parameters (hazard multiplier k, ellipse gain g) with the same LOCO protocol.
    burn_steps and orientation come from the main calibration; everything uses packets available by each checkpoint."""
    truth = load_truth()
    winds = {c: wind_schedule("CAL01", c)[0] for c in CHECKPOINTS}
    main = json.loads(REPORT.read_text())["final_params_fitted_on_all_5_checkpoints"]
    base = SimParams(model="physics", elliptical=True, burn_steps=main["burn_steps"], wind_is_from=main["wind_is_from"], rows_north=main["rows_north"])
    ks, gs = [0.6, 1.0, 1.6, 2.5, 4.0], [0.0, 0.05, 0.1, 0.2, 0.4, 1.0]
    table = {(k, g): [objective(scores(forecast_at(c, replace(base, rate_scale=k, ellipse_gain=g), members_fit, 11, winds[c]), truth[c]))
                      for c in CHECKPOINTS] for k, g in itertools.product(ks, gs)}
    out = []
    for i, c in enumerate(CHECKPOINTS):
        tr = [j for j in range(5) if j != i]
        k, g = min(table, key=lambda kg: np.mean([table[kg][j] for j in tr]))
        s = scores(forecast_at(c, replace(base, rate_scale=k, ellipse_gain=g), members_eval, 1000 + c, winds[c]), truth[c])
        out.append({"heldout_checkpoint": c, "fitted_k": k, "fitted_gain": g, **s})
    kf, gf = min(table, key=lambda kg: np.mean(table[kg]))
    rep = json.loads(REPORT.read_text())
    rep["physics_elliptical_calibrated"] = {"loco_heldout": out, "final": {"rate_scale": kf, "ellipse_gain": gf},
                                            "mean": {k: float(np.nanmean([o[k] for o in out])) for k in scores_keys(out)},
                                            "note": "textbook gain=1 was tried (grid includes 1.0); see grid values", "grid_gain_values": gs}
    REPORT.write_text(json.dumps(rep, indent=1))
    return rep["physics_elliptical_calibrated"]


def distance_baseline() -> dict:
    """AUC of 'closer to the ignition = more likely affected' per checkpoint, to show what the model adds beyond geometry."""
    truth = load_truth()
    rr, cc = np.indices((64, 64))
    d = np.hypot(rr - IGNITION[0], cc - IGNITION[1])
    out = {}
    for c in CHECKPOINTS:
        m = truth[c]["burnable"] == 1
        out[c] = {"auc_affected": float(roc_auc_score(truth[c]["affected_now"][m], -d[m])),
                  "auc_burning": float(roc_auc_score(truth[c]["burning_now"][m], -d[m]))}
    rep = json.loads(REPORT.read_text())
    rep["distance_to_ignition_baseline"] = out
    REPORT.write_text(json.dumps(rep, indent=1))
    return out


def scores_keys(rows: list[dict]) -> list[str]:
    return [k for k in rows[0] if k not in ("heldout_checkpoint", "fitted_k", "fitted_burn_steps")]


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["orientation_hypotheses"], indent=1))
    print(r["final_params_fitted_on_all_5_checkpoints"])
    for row in r["loco_heldout"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    for n, v in r["baselines_heldout"].items():
        m = v["mean"]
        print(f"{n:45s} brier_aff {m['brier_affected']:.4f} auc_aff {m['auc_affected']:.3f} brier_burn {m['brier_burning']:.4f} auc_burn {m['auc_burning']:.3f}")
    print(r["constant_predictor_brier_affected_oracle_mean"], r["lineage"])
