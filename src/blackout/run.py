"""Produce the Blackout deliverables: submission files, per-checkpoint state files for the UI, blind-scenario sanity checks.

BLIND01 / BLIND02 have no labels, so nothing is scored or tuned on them: fusion settings are the ones leave-one-checkpoint-out
on CAL01 selected most often, and the observation model is fitted on CAL01 only. `python -m blackout.run`.
"""
from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

from fireline.sim.core_env import load_core_env

from . import submission as S
from .evaluate import TARGETS
from .forecast import enforce
from .fusion import FusionConfig, coverage_radius, localised_weights
from .pipeline import fit_obs_model, run_scenario, to_frame
from .study import (
    OUT,
    Runner,
    apply_stack,
    cfg_from,
    fit_stack,
    loco,
    report_row,
    stack_X,
    stacked_correction,
)
from .wind import detect_shifts, detection_lag_study


def chosen_settings() -> FusionConfig:
    rep = json.loads((OUT / "loco_cal01.json").read_text())
    ch = [tuple(v.values()) for v in rep["fusion_settings_chosen_per_fold"].values()]
    length, tau, min_ess = Counter(ch).most_common(1)[0][0]
    return replace(FusionConfig(), length=length, tau=tau, min_ess=min_ess)


def _round(a: np.ndarray, nd: int = 4) -> list:
    return np.round(a, nd).tolist()


def state_file(scenario: str, c: int, r) -> dict:
    conflict_rate = float(r.readings["conflict"].mean()) if len(r.readings) else 0.0
    return {
        "scenario_id": scenario, "cutoff_step": c, "packets_used": int(r.n_readings), "max_available_step": int(r.readings.available_step.max()) if len(r.readings) else None,
        "posterior": {k: _round(v) for k, v in r.marg.items()}, "prior": {k: _round(v) for k, v in r.prior_marg.items()},
        "ess": _round(r.ess, 1), "coverage_radius_cells": _round(r.coverage_radius, 1),
        "uncertainty_binary_entropy": _round(-(r.marg["affected"] * np.log2(np.clip(r.marg["affected"], 1e-6, 1)) + (1 - r.marg["affected"]) * np.log2(np.clip(1 - r.marg["affected"], 1e-6, 1))), 3),
        "wind": {"speed_ms": _round(r.est.speed, 2), "from_deg": _round(r.est.deg, 1), "from_deg_sd": _round(r.est.deg_sd, 1), "n_readings": r.est.n.tolist(),
                 "detected_shifts": detect_shifts(r.est)},
        "source_reliability": r.rel_table.replace({np.nan: None}).to_dict("records"),
        "mean_reliability_by_source": {s: float(g.r.mean()) for s, g in r.readings.groupby("source_id")} if len(r.readings) else {},
        "conflict_rate": conflict_rate, "prior_ensemble": r.ens.info,
    }


def enforce_sequence(scenario: str, q_by_cp: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Re-impose the constraints (monotone affected, burning <= affected, new <= unaffected, new3 <= new6) after any model correction."""
    frames, prev = [], None
    name = {"p_burning_now": "burning", "p_affected_now": "affected", "p_new_affected_3": "new3", "p_new_affected_6": "new6"}
    for c in S.CHECKPOINTS:
        m = enforce({name[k]: v for k, v in q_by_cp[c].items()}, prev)
        prev = m["affected"]
        frames.append(S.frame(scenario, c, m["burning"], m["affected"], m["new3"], m["new6"]))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    from .evaluate import score_all, truth_frame
    cfg = chosen_settings()
    print("fusion settings (from CAL01 leave-one-checkpoint-out):", cfg.length, cfg.tau, cfg.min_ess)
    burnable = load_core_env().burnable
    truth = truth_frame()
    (OUT / "state").mkdir(parents=True, exist_ok=True)

    # --- CAL01: held-out fused predictions, stacked correction trained leave-one-checkpoint-out, constraints re-imposed
    runner = Runner()
    lo = loco(runner, cfg, truth, log=lambda *a: None)
    prior_df = runner.predict(lo["models"][18], cfg, fusion=False)
    chosen = lo["chosen"]
    X_cal, extra = {}, {}
    for c in S.CHECKPOINTS:
        _est, ens = runner.prior(c)
        rd, _ = runner.prepared(c, lo["models"][c], cfg.rel, f"loco{c}")
        _, ess = localised_weights(ens, rd, lo["models"][c], cfg_from((chosen[c]["length"], chosen[c]["tau"], chosen[c]["min_ess"]), cfg))
        extra[c] = {"coverage": coverage_radius(rd, c), "ess": ess}
        X_cal[c] = stack_X(lo["pred"][lo["pred"].cutoff_step == c], prior_df[prior_df.cutoff_step == c], extra[c]["coverage"], extra[c]["ess"])
    cal_fused = lo["pred"]
    cal_stacked = stacked_correction(cal_fused, prior_df, extra, truth)
    cal_stacked = enforce_sequence("CAL01", {c: {k: g.sort_values("cell_id")[k].to_numpy().reshape(64, 64) for k in TARGETS}
                                             for c, g in cal_stacked.groupby("cutoff_step")})
    stack_models = fit_stack(X_cal, truth, S.CHECKPOINTS)          # for the blind scenarios: trained on all five CAL01 checkpoints
    final_rep = {"fused_heldout": report_row(score_all(cal_fused, truth)), "stacked_heldout_after_constraints": report_row(score_all(cal_stacked, truth)),
                 "physics_only": report_row(score_all(prior_df, truth))}
    (OUT / "final_cal01_scores.json").write_text(json.dumps(final_rep, indent=1, default=float))

    # --- blind scenarios
    model = fit_obs_model(S.CHECKPOINTS, cfg.rel, cfg.prior)
    frames_c, frames_u, sanity = [], [], {}
    for sc in ("BLIND01", "BLIND02"):
        res = run_scenario(sc, model, cfg)
        frames_u.append(to_frame(sc, res))
        pf = {c: S.frame(sc, c, r.prior_marg["burning"], r.prior_marg["affected"], r.prior_marg["new3"], r.prior_marg["new6"]) for c, r in res.items()}
        q = {}
        for c, r in res.items():
            fr = S.frame(sc, c, r.marg["burning"], r.marg["affected"], r.marg["new3"], r.marg["new6"])
            q[c] = apply_stack(stack_models, stack_X(fr, pf[c], r.coverage_radius, r.ess))
        corrected = enforce_sequence(sc, q)
        frames_c.append(corrected)
        for c, r in res.items():
            (OUT / "state" / f"{sc}_{c}.json").write_text(json.dumps(state_file(sc, c, r)))
        aff = [float(r.marg["affected"].sum()) for r in res.values()]
        caff = [float(corrected[corrected.cutoff_step == c].p_affected_now.sum()) for c in S.CHECKPOINTS]
        sanity[sc] = {"expected_affected_cells_fused": aff, "expected_affected_cells_after_stacking": caff,
                      "expected_burning_cells_fused": [float(r.marg["burning"].sum()) for r in res.values()],
                      "affected_monotone": all(b >= a for a, b in itertools.pairwise(caff)),
                      "packets_used": [int(r.n_readings) for r in res.values()],
                      "posterior_vs_prior_mean_abs_diff_affected": [float(np.abs(r.marg["affected"] - r.prior_marg["affected"])[burnable].mean()) for r in res.values()],
                      "detected_wind_shifts": detection_lag_study(sc)["shifts"],
                      "note": "No truth exists for blind scenarios: these are ensemble expectations and consistency checks, not accuracy."}
    files = [(pd.concat(frames_c, ignore_index=True), "blackout_predictions.csv", ["BLIND01", "BLIND02"]),
             (pd.concat(frames_u, ignore_index=True), "blackout_predictions_uncorrected.csv", ["BLIND01", "BLIND02"]),
             (cal_stacked, "calibration_predictions.csv", ["CAL01"])]
    for df, name, sc in files:
        problems = S.validate(df, sc, burnable)
        print(name, len(df), "problems:", problems or "none")
        if problems:
            raise SystemExit(1)
        S.write(df, name)
    sanity["CAL01_truth_affected_cells_for_scale"] = [170, 569, 1211, 2060, 2920]
    (OUT / "blind_sanity.json").write_text(json.dumps(sanity, indent=1))
    print(json.dumps({k: v for k, v in sanity.items() if k.startswith("BLIND")}, indent=1)[:1800])
    print({k: round(sum(v["brier"] for v in x["mean"].values()), 4) for k, x in final_rep.items()})


if __name__ == "__main__":
    main()
