"""Online source reliability: bias, spread, cross-source conflict and latency. No truth is used here.

Bias: for each source and 6-step window, readings of cells the PHYSICS PRIOR says are unaffected (no ensemble member has
ignited them yet) should sit at the source's healthy baseline. The deviation is the source's offset; it is estimated per
reading from the nearest such readings (so a regional bias is caught) and shrunk toward the window-level offset.
Reliability r in (0, 1] tempers a reading's log-likelihood: r = exp(-|offset|/s_b) * exp(-c * conflict) * exp(-lambda * latency)
* spread factor * quality_hint^gamma. The constants (s_b, c, lambda, gamma) are fitted on CAL01 by leave-one-checkpoint-out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .obs import SOURCES, ObsModel
from .prior import Ensemble

WIN = 6


@dataclass
class RelConfig:
    s_bias: float = 0.15
    c_conflict: float = 1.0
    lam_latency: float = 0.03
    gamma_quality: float = 0.5
    use_bias_correction: bool = True
    use_bias_penalty: bool = True
    use_conflict: bool = True
    use_latency: bool = True
    use_quality: bool = True
    use_spread: bool = True
    knn: int = 25
    shrink: float = 15.0
    min_window_n: int = 15
    unknown_r: float = 0.8


def prior_unaffected(ens: Ensemble, rows: np.ndarray, cols: np.ndarray, t: np.ndarray) -> np.ndarray:
    a = ens.arrival[:, rows, cols].astype(np.int32)
    return ~((a >= 0) & (a <= t[None, :])).any(0)


def estimate_offsets(df: pd.DataFrame, certain: np.ndarray, model: ObsModel, cfg: RelConfig) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns (per-reading offset, per source-window table)."""
    off = np.zeros(len(df))
    unknown = np.zeros(len(df), dtype=bool)
    win = (df.event_step.to_numpy() // WIN)
    rows = []
    xy = df[["row", "col"]].to_numpy(float)
    val = df.thermal_value.to_numpy()
    for s in SOURCES:
        ms = (df.source_id == s).to_numpy()
        for w in np.unique(win[ms]):
            sel = np.where(ms & (win == w))[0]
            cert = sel[certain[sel]]
            n_c = len(cert)
            row = {"source": s, "window_start": int(w * WIN), "n_readings": len(sel), "n_certain_unaffected": n_c}
            if n_c >= cfg.min_window_n:
                d_win = float(np.median(val[cert]) - model.baseline[s])
                tree = cKDTree(xy[cert])
                k = min(cfg.knn, n_c)
                dist, idx = tree.query(xy[sel], k=k)
                dist, idx = np.atleast_2d(dist.T).T if k == 1 else dist, idx if k > 1 else idx[:, None]
                loc = np.median(val[cert][idx], axis=1) - model.baseline[s]
                n_near = (dist < 15).sum(1) if k > 1 else (dist < 15).astype(int)
                off[sel] = (n_near * loc + cfg.shrink * d_win) / (n_near + cfg.shrink)
                resid = val[cert] - np.median(val[cert])
                mad = float(np.median(np.abs(resid)) * 1.4826)
                row.update(offset_window=d_win, offset_abs_median=float(np.median(np.abs(off[sel]))), spread=mad,
                           spread_ratio=mad / max(model.spread0[s], 1e-6))
            else:
                unknown[sel] = True
                row.update(offset_window=float("nan"), offset_abs_median=float("nan"), spread=float("nan"), spread_ratio=float("nan"))
            rows.append(row)
    tab = pd.DataFrame(rows)
    return np.where(unknown, 0.0, off), tab.assign() if len(tab) else tab


def conflicts(df: pd.DataFrame, corrected: np.ndarray, hi: float = 0.6, lo: float = 0.3) -> np.ndarray:
    """1.0 where a reading says 'hot' (>hi) while another source says 'cool' (<lo) on the same cell within +-1 step, or vice versa."""
    key: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    cell = (df.row.to_numpy() * 64 + df.col.to_numpy())
    ev = df.event_step.to_numpy()
    src = df.source_id.map({s: i for i, s in enumerate(SOURCES)}).to_numpy()
    for i in range(len(df)):
        key.setdefault((int(cell[i]), int(ev[i])), []).append((i, int(src[i]), float(corrected[i])))
    flag = np.zeros(len(df))
    for i in range(len(df)):
        for dt in (-1, 0, 1):
            for j, sj, vj in key.get((int(cell[i]), int(ev[i]) + dt), ()):
                if sj != src[i] and ((corrected[i] > hi and vj < lo) or (corrected[i] < lo and vj > hi)):
                    flag[i] = 1.0
    return flag


def reliability(df: pd.DataFrame, offsets: np.ndarray, conflict: np.ndarray, tab: pd.DataFrame, cfg: RelConfig) -> np.ndarray:
    r = np.ones(len(df))
    if cfg.use_bias_penalty:
        r *= np.exp(-np.abs(offsets) / cfg.s_bias)
    if cfg.use_conflict:
        r *= np.exp(-cfg.c_conflict * conflict)
    if cfg.use_latency:
        r *= np.exp(-cfg.lam_latency * df.lat.to_numpy())
    if cfg.use_quality:
        r *= np.clip(df.quality_hint.to_numpy(), 0.05, 1.0) ** cfg.gamma_quality
    if len(tab):
        key = {(a, b): (c, d) for a, b, c, d in zip(tab.source, tab.window_start, tab.n_certain_unaffected, tab.spread_ratio, strict=True)}
        w0 = (df.event_step.to_numpy() // WIN) * WIN
        for i, (s, w) in enumerate(zip(df.source_id.to_numpy(), w0, strict=True)):
            n_c, sr = key[(s, int(w))]
            if n_c < cfg.min_window_n:
                r[i] *= cfg.unknown_r
            elif cfg.use_spread and sr > 1.0:
                r[i] *= 1.0 / sr ** 2
    return np.clip(r, 0.02, 1.0)
