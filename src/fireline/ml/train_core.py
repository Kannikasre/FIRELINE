"""Train and validate the ignition models on core_reference/historical_transitions.csv (Phase 2).

Leakage-safe: GroupKFold by scenario_id (120 scenarios), imputation and thresholds fitted inside each training fold.
All numbers are written to reports/models/core_ignition_metrics.json; nothing is hand-entered.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from fireline.core.config import ROOT
from fireline.data import service
from fireline.data.pipeline import DEFAULT_STEPS, StepConfig, run_pipeline

from .ignition_models import FEATURES, HgbIgnition, LogisticIgnition, PhysicsIgnition, make

MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "models"
KINDS = ["base_rate", "logistic", "physics", "hgb"]


def load_transitions() -> tuple[pd.DataFrame, dict]:
    service.ensure_blackout_raw()
    raw = pd.read_csv(service.RAW_BLACKOUT / "core_reference" / "historical_transitions.csv")
    m, _ = service.auto_mapping(raw, "transitions")
    steps = [s for s in DEFAULT_STEPS["transitions"] if s.name != "impute"] + [StepConfig("impute", False)]
    res = run_pipeline(raw, m, steps)
    df = res.df.drop(columns=["_touch"]).rename(columns={"fuel_moisture": "moisture"}).reset_index(drop=True)
    return df, {"rows_raw": len(raw), "rows_clean": len(df), "moisture_missing": int(df["moisture"].isna().sum())}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    k = max(int(0.1 * len(y)), 1)
    top = np.argsort(-p)[:k]
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)), "ece": ece(y, p),
            "f1": float(f1_score(y, p >= thr)), "precision_at_10pct": float(y[top].mean())}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    ts = np.linspace(0.05, 0.8, 76)
    return float(ts[int(np.argmax([f1_score(y, p >= t) for t in ts]))])


def group_bootstrap(y, p, groups, thr, n=300, seed=0):
    """95% CI resampling whole scenarios (the unit of independence)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    out = {k: [] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "f1", "precision_at_10pct")}
    for _ in range(n):
        ii = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[ii])) < 2:
            continue
        for k, v in metrics(y[ii], p[ii], thr).items():
            out[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kinds: list[str], k: int = 5) -> dict:
    oof = {kind: np.zeros(len(y)) for kind in kinds}
    thr = {kind: [] for kind in kinds}
    fold_auc = {kind: [] for kind in kinds}
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        for kind in kinds:
            mdl = make(kind).fit(X[tr], y[tr])
            thr[kind].append(best_f1_threshold(y[tr], mdl.proba(X[tr])))
            oof[kind][te] = mdl.proba(X[te])
            fold_auc[kind].append(float(roc_auc_score(y[te], oof[kind][te])) if kind != "base_rate" else 0.5)
    return {"oof": oof, "thr": {kd: float(np.mean(v)) for kd, v in thr.items()}, "fold_auc": fold_auc}


def paired_auc_diff(y, pa, pb, groups, n=300, seed=1):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
        d.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    return float(np.mean(d)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": b, "mean_pred": float(p[idx == b].mean()), "frac_pos": float(y[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).sum() > 0]


def curves(y, p, pts=60):
    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    a = np.linspace(0, len(fpr) - 1, pts).astype(int)
    b = np.linspace(0, len(pr) - 1, pts).astype(int)
    return {"roc": {"fpr": fpr[a].tolist(), "tpr": tpr[a].tolist()}, "pr": {"precision": pr[b].tolist(), "recall": rc[b].tolist()}}


def permutation_importance(kind: str, X, y, groups, repeats=5, seed=0):
    """AUC drop when a feature is shuffled, measured on held-out folds."""
    rng = np.random.default_rng(seed)
    drops = np.zeros(X.shape[1])
    n = 0
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        mdl = make(kind).fit(X[tr], y[tr])
        base = roc_auc_score(y[te], mdl.proba(X[te]))
        for j in range(X.shape[1]):
            for _ in range(repeats):
                Xs = X[te].copy()
                Xs[:, j] = rng.permutation(Xs[:, j])
                drops[j] += base - roc_auc_score(y[te], mdl.proba(Xs))
        n += repeats
    return {f: float(d / n) for f, d in zip(FEATURES, drops, strict=True)}


def robustness_missing(kinds, X, y, groups):
    """Held-out AUC when one input is unavailable (set to NaN; models fall back to the training median or native NaN)."""
    out = {kd: {} for kd in kinds}
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        for kd in kinds:
            mdl = make(kd).fit(X[tr], y[tr])
            for j, f in enumerate(FEATURES):
                Xm = X[te].copy()
                Xm[:, j] = np.nan
                if kd == "hgb" or j == 1:
                    pass
                else:  # fixed-input models cannot take NaN: substitute the training median (the honest 'missing' treatment)
                    Xm[:, j] = np.median(X[tr][:, j][~np.isnan(X[tr][:, j])])
                out[kd].setdefault(f, []).append(float(roc_auc_score(y[te], mdl.proba(Xm))))
    return {kd: {f: float(np.mean(v)) for f, v in d.items()} for kd, d in out.items()}


def run(seed: int = 0) -> dict:
    t0 = time.time()
    df, prep = load_transitions()
    X = df[FEATURES].to_numpy(float)
    y = df["ignited_next_step"].to_numpy(int)
    g = df["scenario_id"].to_numpy()
    cv = cross_validate(X, y, g, KINDS)
    res: dict = {"data": {**prep, "positive_rate": float(y.mean()), "scenarios": len(np.unique(g)),
                          "validation": "5-fold GroupKFold by scenario_id; out-of-fold predictions pooled; "
                                        "bootstrap CIs resample scenarios; F1 threshold chosen on training folds only"},
                 "models": {}}
    for kd in KINDS:
        p, thr = cv["oof"][kd], cv["thr"][kd]
        res["models"][kd] = {"metrics": metrics(y, p, thr), "ci95": group_bootstrap(y, p, g, thr), "f1_threshold": thr,
                             "fold_auc": cv["fold_auc"][kd], "reliability": reliability(y, p), "curves": curves(y, p)}
    d, ci = paired_auc_diff(y, cv["oof"]["hgb"], cv["oof"]["logistic"], g)
    margin = 0.01
    keep = "hgb" if ci[0] > margin else "logistic"
    res["selection"] = {"hgb_minus_logistic_auc": d, "ci95": ci, "rule": f"keep gradient boosting only if the lower CI bound of the AUC gain exceeds {margin}",
                        "selected": keep}
    d2, ci2 = paired_auc_diff(y, cv["oof"]["logistic"], cv["oof"]["physics"], g)
    res["logistic_minus_physics_auc"] = {"mean": d2, "ci95": ci2}
    res["importance_logistic"] = permutation_importance("logistic", X, y, g)
    res["importance_hgb"] = permutation_importance("hgb", X, y, g)
    res["robustness_missing_input_auc"] = robustness_missing(["logistic", "physics", "hgb"], X, y, g)
    # final models fitted on all data (their metrics above are out-of-fold, not in-sample)
    lg = LogisticIgnition().fit(X, y)
    ph = PhysicsIgnition().fit(X, y)
    hg = HgbIgnition().fit(X, y)
    res["final_logistic_coefficients_per_unit"] = lg.raw_coefficients()
    res["final_logistic_standardised_coef"] = dict(zip(FEATURES, lg.coef.tolist(), strict=True))
    res["final_physics_parameters"] = ph.params()
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (MODELS / "core_logistic.json").write_text(lg.to_json())
    (MODELS / "core_physics.json").write_text(ph.to_json())
    import pickle
    (MODELS / "core_hgb.pkl").write_bytes(pickle.dumps(hg))
    res["lineage"] = {"seconds": round(time.time() - t0, 1), "rows": len(df), "seed": seed,
                      "features": FEATURES, "target": "ignited_next_step"}
    (REPORTS / "core_ignition_metrics.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = run()
    for kd, v in r["models"].items():
        m = v["metrics"]
        print(f"{kd:10s} AUC {m['roc_auc']:.3f} {v['ci95']['roc_auc']}  PR {m['pr_auc']:.3f} Brier {m['brier']:.4f} LL {m['log_loss']:.4f} ECE {m['ece']:.3f} F1 {m['f1']:.3f}")
    print(r["selection"], r["logistic_minus_physics_auc"])
    print(r["final_logistic_coefficients_per_unit"], r["final_physics_parameters"])
    print(r["importance_logistic"]); print(r["robustness_missing_input_auc"])
