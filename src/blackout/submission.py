"""Submission files and their validator. The format is ASSUMED (the brief gives none); everything is in COLUMNS and
validate() so it is easy to change.

submission/blackout_predictions.csv: scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_new_affected_3, p_new_affected_6
(2 blind scenarios x 5 checkpoints x 4096 cells = 40,960 rows). calibration_predictions.csv has the same columns for CAL01.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fireline.core.config import ROOT

COLUMNS = ["scenario_id", "cutoff_step", "cell_id", "p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]
PROB = COLUMNS[3:]
CHECKPOINTS = [18, 30, 42, 54, 66]
OUT = ROOT / "submission"


def cell_ids() -> list[str]:
    return [f"C{i:04d}" for i in range(4096)]


def frame(scenario: str, cutoff: int, burning: np.ndarray, affected: np.ndarray, new3: np.ndarray, new6: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"scenario_id": scenario, "cutoff_step": cutoff, "cell_id": cell_ids(), "p_burning_now": burning.ravel(),
                         "p_affected_now": affected.ravel(), "p_new_affected_3": new3.ravel(), "p_new_affected_6": new6.ravel()})


def validate(df: pd.DataFrame, scenarios: list[str], burnable: np.ndarray, tol: float = 1e-6) -> list[str]:
    """Returns a list of problems (empty = valid)."""
    bad: list[str] = []
    if list(df.columns) != COLUMNS:
        return [f"columns must be {COLUMNS}"]
    exp = len(scenarios) * len(CHECKPOINTS) * 4096
    if len(df) != exp:
        bad.append(f"expected {exp} rows, found {len(df)}")
    if df[PROB].isna().any().any():
        bad.append("NaN probabilities")
    if ((df[PROB] < 0) | (df[PROB] > 1)).any().any():
        bad.append("probability outside [0, 1]")
    if df.duplicated(["scenario_id", "cutoff_step", "cell_id"]).any():
        bad.append("duplicate (scenario, cutoff, cell) keys")
    if set(df.scenario_id) != set(scenarios) or set(df.cutoff_step) != set(CHECKPOINTS):
        bad.append("scenario or checkpoint set differs from the expected one")
    if (df.p_new_affected_6 < df.p_new_affected_3 - tol).any():
        bad.append("p_new_affected_6 < p_new_affected_3")
    if (df.p_burning_now > df.p_affected_now + tol).any():
        bad.append("p_burning_now > p_affected_now")
    if (df.p_new_affected_6 > 1 - df.p_affected_now + tol).any():
        bad.append("new spread probability exceeds the chance the cell is still unaffected")
    unb = df.cell_id.str[1:].astype(int).map(lambda i: not burnable.ravel()[i])
    if (df.loc[unb, PROB] > tol).any().any():
        bad.append("non-zero probability on an unburnable cell")
    for sc, g in df.groupby("scenario_id"):
        if g.duplicated(["cutoff_step", "cell_id"]).any():
            continue                       # already reported as duplicate keys; the pivot below needs unique keys
        a = g.pivot(index="cell_id", columns="cutoff_step", values="p_affected_now")
        if (a.diff(axis=1).dropna(axis=1) < -tol).any().any():
            bad.append(f"{sc}: p_affected_now decreases between checkpoints")
    return bad


def write(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    df.to_csv(p, index=False, float_format="%.6g")
    return p
