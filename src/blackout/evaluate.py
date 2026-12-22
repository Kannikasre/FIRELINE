"""Scoring of Blackout predictions against CAL01 truth (the only labelled scenario)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from fireline.data import service

TARGETS = {"p_burning_now": "burning_now", "p_affected_now": "affected_now", "p_new_affected_3": "new_affected_3", "p_new_affected_6": "new_affected_6"}


def truth_frame() -> pd.DataFrame:
    service.ensure_blackout_raw()
    return pd.read_csv(service.RAW_BLACKOUT / "calibration_truth.csv")


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def score_checkpoint(pred: pd.DataFrame, truth: pd.DataFrame, cutoff: int) -> dict[str, dict[str, float]]:
    """Metrics over BURNABLE cells (unburnable cells are trivially 0 and would inflate every score)."""
    p = pred[pred.cutoff_step == cutoff].sort_values("cell_id").reset_index(drop=True)
    t = truth[truth.cutoff_step == cutoff].sort_values("cell_id").reset_index(drop=True)
    m = t.burnable.to_numpy() == 1
    out = {}
    for pc, tc in TARGETS.items():
        y, q = t[tc].to_numpy()[m], np.clip(p[pc].to_numpy()[m], 1e-4, 1 - 1e-4)
        both = 0 < y.sum() < len(y)
        out[tc] = {"brier": float(brier_score_loss(y, q)), "log_loss": float(log_loss(y, q, labels=[0, 1])),
                   "auc": float(roc_auc_score(y, q)) if both else float("nan"),
                   "pr_auc": float(average_precision_score(y, q)) if both else float("nan"), "ece": _ece(y, q),
                   "base_rate": float(y.mean()), "expected_count": float(q.sum()), "true_count": float(y.sum())}
    return out


def score_all(pred: pd.DataFrame, truth: pd.DataFrame | None = None) -> dict:
    truth = truth_frame() if truth is None else truth
    per = {int(c): score_checkpoint(pred, truth, int(c)) for c in sorted(pred.cutoff_step.unique())}
    mean = {tc: {k: float(np.nanmean([per[c][tc][k] for c in per])) for k in ("brier", "log_loss", "auc", "pr_auc", "ece")} for tc in TARGETS.values()}
    return {"per_checkpoint": per, "mean": mean}


def summarize(res: dict) -> str:
    return "  ".join(f"{t}: Brier {v['brier']:.4f} AUC {v['auc']:.3f} PR {v['pr_auc']:.3f}" for t, v in res["mean"].items())
