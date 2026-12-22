"""Vulnerability / risk maps. Definitions are in docs/RISK_DEFINITION.md.

S(c)   static susceptibility  = mean over wind scenarios (16 bearings x speeds {0,4,8,12} m/s) of
                                H(c; w) = 1 - prod_{n in 8 neighbours} (1 - p_{n->c}(w)),
        the chance that cell c ignites in one 10-minute step if all its neighbours burn. 0 on unburnable cells.
B_h(c) dynamic burn probability = ensemble share of members in which c is affected within h steps (needs ignition + wind).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fireline.core.config import ROOT
from fireline.sim.core_env import Env, load_core_env
from fireline.sim.engine import EdgeCache, SimParams

BEARINGS = np.arange(0, 360, 22.5)
SPEEDS = (0.0, 4.0, 8.0, 12.0)


def susceptibility(env: Env, params: SimParams | None = None) -> np.ndarray:
    ec = EdgeCache(env, params or SimParams())
    acc = np.zeros(env.shape)
    n = 0
    for deg in BEARINGS:
        for u in SPEEDS:
            if u == 0.0 and deg > 0:
                continue
            P = ec.get(u, float(deg), 0.0)
            acc += 1.0 - np.prod(1.0 - P, axis=0)
            n += 1
    return np.where(env.burnable, acc / n, 0.0)


def rank_regions(score: np.ndarray, burnable: np.ndarray, top: int = 5, min_cells: int = 12) -> list[dict]:
    """Connected clusters of the highest-risk decile; returns the `top` clusters by mean risk."""
    from scipy import ndimage
    sm = ndimage.gaussian_filter(np.where(burnable, score, score[burnable].mean()), 2.0)   # cell-scale noise -> regions
    thr = np.quantile(sm[burnable], 0.9)
    lab, n = ndimage.label((sm >= thr) & burnable, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() >= min_cells:
            rr, cc = np.nonzero(m)
            out.append({"cells": int(m.sum()), "mean_risk": float(score[m].mean()), "centroid_row": float(rr.mean()),
                        "centroid_col": float(cc.mean()), "area_ha": float(m.sum())})  # 100 m cell = 1 ha
    return sorted(out, key=lambda r: -r["mean_risk"])[:top]


def validate_against_cal01(members: int = 100) -> dict:
    """Does the map rank the cells CAL01 actually burned (affected by step 66)? Held-out w.r.t. the model (trained on transitions)."""
    from fireline.sim.calibrate import IGNITION, load_truth
    from fireline.sim.engine import simulate
    from fireline.sim.wind_est import wind_schedule
    env = load_core_env()
    truth = load_truth()[66]
    m = truth["burnable"] == 1
    y = truth["affected_now"][m]
    S = susceptibility(env)
    out = {"burned_share_of_burnable": float(y.mean()),
           "static_susceptibility": {"roc_auc": float(roc_auc_score(y, S[m])), "pr_auc": float(average_precision_score(y, S[m]))}}
    rr, cc = np.indices(env.shape)
    dist = np.hypot(rr - IGNITION[0], cc - IGNITION[1])
    out["distance_to_ignition_only"] = {"roc_auc": float(roc_auc_score(y, -dist[m]))}
    params_file = ROOT / "models" / "core_sim_params.json"
    p = SimParams(**json.loads(params_file.read_text())) if params_file.exists() else SimParams()
    w, _ = wind_schedule("CAL01", 66)
    _, res = simulate(env, [IGNITION], w, 66, p, members, 21)
    B = res.affected(66).mean(0)
    out["dynamic_burn_probability_66"] = {"roc_auc": float(roc_auc_score(y, B[m])), "pr_auc": float(average_precision_score(y, B[m])),
                                          "note": "uses parameters fitted on CAL01, so this is in-sample for k and burn duration"}
    out["top_regions_static"] = rank_regions(S, env.burnable)
    (ROOT / "reports" / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "models" / "risk_validation.json").write_text(json.dumps(out, indent=1))
    return out
