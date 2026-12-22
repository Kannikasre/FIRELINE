"""Phase 3 (tabular): two models on real FPA-FOD records, evaluated on held-out years.

Task A "vulnerability": P(final size >= 100 acres | an ignition occurs), from location, day of year, cause, owner, state.
Task B "ignition occurrence": P(at least one fire in a 1-degree cell in a given week), from location and week.
No weather, terrain or fuel is available in this dataset, so both models are climatology-like by construction.
Hyper-parameters are chosen on the validation years; the test years are scored once.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import itertools

from fireline.data.fpa_fod import TEST_YEARS, TRAIN_YEARS, VALID_YEARS

SEED = 20261221
rng = np.random.default_rng(SEED)
d = pd.read_csv(ROOT / "data/processed/fpa_fod.csv.gz")
tr, va, te = (d[d.year.between(*r)] for r in (TRAIN_YEARS, VALID_YEARS, TEST_YEARS))


def ece(y, p, bins=10):
    b = np.minimum((p * bins / max(p.max(), 1e-9)).astype(int), bins - 1) if p.max() > 0 else np.zeros(len(p), int)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def reliability(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-12
    out = []
    for lo, hi in itertools.pairwise(q):
        m = (p >= lo) & (p < hi)
        if m.any():
            out.append({"mean_pred": float(p[m].mean()), "observed": float(y[m].mean()), "n": int(m.sum())})
    return out


def boot_ci(y, p, fn, n=200):
    idx = np.arange(len(y)); r = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() != y[s].max():
            r.append(fn(y[s], p[s]))
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def score(y, p, prevalence):
    return {"roc_auc": float(roc_auc_score(y, p)), "roc_auc_ci95": boot_ci(y, p, roc_auc_score),
            "pr_auc": float(average_precision_score(y, p)), "pr_auc_ci95": boot_ci(y, p, average_precision_score),
            "brier": float(brier_score_loss(y, p)), "brier_skill_vs_prevalence": float(1 - brier_score_loss(y, p) / brier_score_loss(y, np.full(len(y), prevalence))),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), "ece": ece(y, p), "reliability": reliability(y, p), "n": len(y), "positives": int(y.sum())}


def fit_hgb(Xtr, ytr, Xva, yva, cats, grid):
    best = None
    for lr, leaves, l2 in grid:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=400, early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=15, categorical_features=cats, random_state=SEED)
        m.fit(Xtr, ytr)
        ll = log_loss(yva, np.clip(m.predict_proba(Xva)[:, 1], 1e-6, 1 - 1e-6))
        print(f"  lr={lr} leaves={leaves} l2={l2} valid logloss={ll:.5f} iters={m.n_iter_}", flush=True)
        if best is None or ll < best[0]:
            best = (ll, m, (lr, leaves, l2))
    return best


GRID = [(0.1, 31, 0.0), (0.1, 63, 1.0), (0.05, 31, 1.0)]
report = {"seed": SEED, "train_years": TRAIN_YEARS, "valid_years": VALID_YEARS, "test_years": TEST_YEARS, "data": "real: FPA-FOD 1992-2015"}

# ---------------- Task A: P(large | ignition) ----------------
print("Task A", flush=True)
CAT = ["cause", "owner", "STATE"]
codes = {c: pd.Categorical(tr[c]).categories for c in CAT}
def XA(df):
    x = pd.DataFrame({"lat": df.LATITUDE.values, "lon": df.LONGITUDE.values, "doy": df.doy.values})
    for c in CAT:
        x[c] = pd.Categorical(df[c], categories=codes[c]).codes  # unseen levels become -1 (treated as missing)
    return x
cats = [False, False, False, True, True, True]
Xtr, Xva, Xte = XA(tr), XA(va), XA(te)
ytr, yva, yte = tr.large.values, va.large.values, te.large.values
ll, mA, hp = fit_hgb(Xtr, ytr, Xva, yva, cats, GRID)
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(mA.predict_proba(Xva)[:, 1], yva)
pA = iso.predict(mA.predict_proba(Xte)[:, 1])
prev = float(ytr.mean())
# baselines: constant prevalence; state x month rate from train
tr_m = tr.assign(month=((tr.doy - 1) // 31).clip(upper=11)); te_m = te.assign(month=((te.doy - 1) // 31).clip(upper=11))
rate = tr_m.groupby(["STATE", "month"]).large.agg(["sum", "count"])
sm = (rate["sum"] + prev * 20) / (rate["count"] + 20)
pBase = np.array([sm.get((s, m), prev) for s, m in zip(te_m.STATE, te_m.month)])
imp = {}
from sklearn.inspection import permutation_importance

sub = rng.choice(len(Xte), 40000, replace=False)
pi = permutation_importance(mA, Xte.iloc[sub], yte[sub], scoring="roc_auc", n_repeats=3, random_state=SEED)
imp = {c: float(v) for c, v in zip(Xte.columns, pi.importances_mean)}
report["A_vulnerability"] = {"definition": "P(final size >= 100 acres | ignition), calibrated by isotonic regression fitted on validation years",
                             "hyperparameters": dict(zip(("learning_rate", "max_leaf_nodes", "l2"), hp)), "train_prevalence": prev,
                             "model": score(yte, pA, prev), "baseline_constant": score(yte, np.full(len(yte), prev), prev) | {"roc_auc": 0.5},
                             "baseline_state_month": score(yte, pBase, prev), "permutation_importance_auc_drop": imp}
with open(ROOT / "models/vulnerability_hgb.pkl", "wb") as f:
    pickle.dump({"model": mA, "iso": iso, "categories": {c: list(v) for c, v in codes.items()}, "features": list(Xtr.columns)}, f)

# ---------------- Task B: ignition occurrence per 1-degree cell-week ----------------
print("Task B", flush=True)
def agg(df):
    g = df.assign(cl=np.floor(df.LATITUDE).astype(int), co=np.floor(df.LONGITUDE).astype(int), wk=np.minimum((df.doy - 1) // 7, 51))
    return g.groupby(["cl", "co", "wk", "year"]).size().rename("n").reset_index()
cells = tr.assign(cl=np.floor(tr.LATITUDE).astype(int), co=np.floor(tr.LONGITUDE).astype(int)).groupby(["cl", "co"]).size()
cells = cells[cells >= 5].index.to_frame(index=False)           # universe: cells with >= 5 fires in the training years
def panel(years):
    ys = np.arange(years[0], years[1] + 1)
    full = cells.merge(pd.DataFrame({"wk": np.arange(52)}), how="cross").merge(pd.DataFrame({"year": ys}), how="cross")
    a = agg(d[d.year.between(*years)])
    full = full.merge(a, on=["cl", "co", "wk", "year"], how="left")
    full["y"] = (full.n.fillna(0) > 0).astype(np.int8)
    return full
Ptr, Pva, Pte = panel(TRAIN_YEARS), panel(VALID_YEARS), panel(TEST_YEARS)
print("  panel rows", len(Ptr), len(Pva), len(Pte), "prevalence", float(Ptr.y.mean()), flush=True)
fe = ["cl", "co", "wk"]
ll, mB, hp = fit_hgb(Ptr[fe], Ptr.y, Pva[fe], Pva.y, [False] * 3, GRID)
pB = mB.predict_proba(Pte[fe])[:, 1]
# baseline: climatology (train mean of y per cell x week) smoothed toward cell mean
clim = Ptr.groupby(["cl", "co", "wk"]).y.mean(); cellm = Ptr.groupby(["cl", "co"]).y.mean(); pre = float(Ptr.y.mean())
key = list(zip(Pte.cl, Pte.co, Pte.wk))
pC = np.array([min(max(clim.get(k, cellm.get((k[0], k[1]), pre)), 1e-4), 1 - 1e-4) for k in key])
prevB = float(Ptr.y.mean())
report["B_ignition_occurrence"] = {"definition": "P(>=1 recorded fire in a 1x1 degree cell in a given week); universe = cells with >=5 train-period fires, so it is conditional on historically active cells",
                                   "hyperparameters": dict(zip(("learning_rate", "max_leaf_nodes", "l2"), hp)), "train_prevalence": prevB,
                                   "model": score(Pte.y.values, pB, prevB), "baseline_climatology_cell_week": score(Pte.y.values, pC, prevB),
                                   "baseline_constant": score(Pte.y.values, np.full(len(Pte), prevB), prevB) | {"roc_auc": 0.5}}
with open(ROOT / "models/ignition_occurrence_hgb.pkl", "wb") as f:
    pickle.dump({"model": mB, "features": fe}, f)
(ROOT / "reports/models").mkdir(parents=True, exist_ok=True)
(ROOT / "reports/models/tabular_metrics.json").write_text(json.dumps(report, indent=1))
for k in ("A_vulnerability", "B_ignition_occurrence"):
    for n, v in report[k].items():
        if isinstance(v, dict) and "roc_auc" in v:
            print(k, n, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a in ("roc_auc", "pr_auc", "brier_skill_vs_prevalence", "log_loss", "ece")})
