"""Thermal observation model: P(reading | true state of the cell), per source. Learned on CAL01 only.

States: 0 unaffected, 1 burning, 2 burnt-out. A reading is a fraction in [0, 1] (exact 0 and 1 are clipping atoms), so the
density is a histogram: atom at 0, 16 interior bins, atom at 1. Readings are bias-corrected online before they reach it.

Labels from CAL01 truth (never from blind scenarios), using only checkpoints in `allowed` (leave-one-checkpoint-out):
  * event_step == checkpoint c: the exact state (burning_now / affected_now) at c;
  * unaffected: the cell is still unaffected at some allowed checkpoint c >= event_step;
  * burnt-out: the cell was affected at an allowed checkpoint c1 <= event_step - 12 (burning always ends within 12 steps).
Burning-vs-burnt is therefore only observed exactly at checkpoint steps, which is why the burning class is small.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from fireline.data import service
from fireline.data.availability import available_packets
from fireline.data.pipeline import DEFAULT_STEPS, run_pipeline

from .evaluate import truth_frame

SOURCES = ["DRONE_A", "DRONE_B", "GROUND_A", "SAT_A"]
NB = 18
CHECKPOINTS = [18, 30, 42, 54, 66]


def bin_index(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0, 0, np.where(v >= 1, NB - 1, 1 + np.minimum((v * 16).astype(int), 15)))


@lru_cache(maxsize=1)
def _raw_thermal() -> pd.DataFrame:
    service.ensure_blackout_raw()
    return pd.read_csv(service.RAW_BLACKOUT / "thermal_packets.csv")


def clean_thermal(raw: pd.DataFrame) -> pd.DataFrame:
    m, _ = service.auto_mapping(raw, "thermal")
    df = run_pipeline(raw, m, DEFAULT_STEPS["thermal"]).df.drop(columns=["_touch"])
    df = df.dropna(subset=["thermal_value"]).copy()
    df["row"] = df.cell_id.str[1:].astype(int) // 64
    df["col"] = df.cell_id.str[1:].astype(int) % 64
    df["lat"] = df.available_step - df.event_step
    return df.reset_index(drop=True)


@lru_cache(maxsize=64)
def available_thermal(scenario_id: str, cutoff: int) -> pd.DataFrame:
    """Packets with available_step <= cutoff, filtered BEFORE cleaning (no look-ahead through de-duplication or imputation)."""
    return clean_thermal(available_packets(_raw_thermal(), cutoff, scenario_id))


def label_readings(df: pd.DataFrame, allowed: list[int]) -> pd.Series:
    """State label (0/1/2) or NaN, derived from CAL01 truth restricted to `allowed` checkpoints."""
    t = truth_frame()
    t = t[t.cutoff_step.isin(allowed)]
    A = t.pivot(index="cell_id", columns="cutoff_step", values="affected_now")
    B = t.pivot(index="cell_id", columns="cutoff_step", values="burning_now")
    a = A.reindex(df.cell_id).to_numpy()
    b = B.reindex(df.cell_id).to_numpy()
    cps = np.array(sorted(allowed))
    ev = df.event_step.to_numpy()
    lab = np.full(len(df), np.nan)
    for j, c in enumerate(cps):
        at = ev == c
        lab[at] = np.where(b[at, j] == 1, 1, np.where(a[at, j] == 1, 2, 0))
    for j, c in enumerate(cps):                     # unaffected at a later-or-equal checkpoint => unaffected now
        m = np.isnan(lab) & (ev <= c) & (a[:, j] == 0)
        lab[m] = 0
    for j, c in enumerate(cps):                     # affected >= 12 steps ago => burnt out
        m = np.isnan(lab) & (ev >= c + 12) & (a[:, j] == 1)
        lab[m] = 2
    return pd.Series(lab, index=df.index)


@dataclass
class ObsModel:
    logdens: np.ndarray                 # (n_sources, 3, NB)
    baseline: dict[str, float]          # per-source median reading of certain-unaffected cells in healthy windows
    spread0: dict[str, float]           # per-source MAD of the same
    n_labels: dict

    def loglik(self, src_idx: np.ndarray, state: np.ndarray, value: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """state: (M, O) codes; value: (O,) corrected readings -> (M, O) log-likelihood.

        alpha scales how much a reading may tell UNAFFECTED from BURNT-OUT (the two classes overlap heavily). alpha=1 uses the
        fitted densities as they are; alpha=0 makes the two states equally likely for every reading, so only 'burning vs not'
        remains informative."""
        b = bin_index(value)
        if alpha >= 1.0:
            return self.logdens[src_idx[None, :], state, b[None, :]]
        lu, lb, lz = (self.logdens[src_idx, k, b] for k in (0, 1, 2))
        cold = 0.5 * (lu + lz)
        table = np.stack([cold + alpha * (lu - cold), lb, cold + alpha * (lz - cold)])          # (3, O)
        return table[state, np.arange(len(b))[None, :]]


def fit(df: pd.DataFrame, allowed: list[int], offsets: np.ndarray | None = None, prior_strength: float = 2.0,
        burn_pool: float = 20.0) -> ObsModel:
    """df: CAL01 cleaned thermal readings. offsets: per-reading bias estimate to subtract before binning (None = no correction)."""
    v = df.thermal_value.to_numpy()
    if offsets is not None:
        v = apply_offset(v, offsets)
    lab = label_readings(df, allowed).to_numpy()
    src = df.source_id.map({s: i for i, s in enumerate(SOURCES)}).to_numpy()
    b = bin_index(v)
    counts = np.zeros((len(SOURCES), 3, NB))
    for s in range(len(SOURCES)):
        for k in range(3):
            m = (src == s) & (lab == k)
            counts[s, k] = np.bincount(b[m], minlength=NB)
    pooled = counts.sum(0) + 1e-9
    dens = np.zeros_like(counts)
    for s in range(len(SOURCES)):
        for k in range(3):
            strength = burn_pool if k == 1 else prior_strength
            prior = pooled[k] / pooled[k].sum()
            dens[s, k] = (counts[s, k] + strength * prior) / (counts[s, k].sum() + strength)
    # density per unit width so atoms (width ~ 0) and interior bins (width 1/16) are comparable? Readings map to bins, so
    # the likelihood is a probability mass per bin; the same mass function is used for every state, which is consistent.
    un = (lab == 0)
    base, spread = {}, {}
    for s, name in enumerate(SOURCES):
        x = df.thermal_value.to_numpy()[un & (src == s)]
        w = pd.Series(x).groupby(df.event_step.to_numpy()[un & (src == s)] // 6).median()
        base[name] = float(w.median())
        spread[name] = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    return ObsModel(np.log(dens), base, spread, {SOURCES[s]: counts[s].sum(1).astype(int).tolist() for s in range(len(SOURCES))})


def apply_offset(v: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Subtract the estimated source bias; readings clipped at 0 or 1 carry no level information and are left alone."""
    out = v - off
    out = np.where((v <= 0) | (v >= 1), v, np.clip(out, 1e-6, 1 - 1e-6))
    return out
