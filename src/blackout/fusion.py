"""Fuse the physics prior with thermal readings: localised ensemble reweighting (a localised particle filter).

For every cell, each prior member gets a weight proportional to exp(tau * sum_o rho(d_o) * r_o * loglik_m(o)), where o runs over
available readings, rho is a Gaussian distance kernel (length L cells), r_o the reading's reliability and loglik_m the
log-probability of the (bias-corrected) reading given that member's state of the cell at the reading's event time.
Cells with no reading nearby keep uniform weights, i.e. the physics prior, and their ensemble spread stays wide.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from fireline.sim.core_env import load_core_env

from .forecast import enforce, marginals
from .obs import SOURCES, ObsModel, apply_offset, available_thermal
from .prior import Ensemble, PriorConfig, build_prior
from .reliability import RelConfig, conflicts, estimate_offsets, prior_unaffected, reliability
from .wind import WindEstimate, estimate_wind


@dataclass
class FusionConfig:
    length: float = 1.5          # kernel length L (cells); chosen on CAL01 (see reports/blackout/loco_cal01.json)
    tau: float = 1.5             # likelihood tempering
    cutoff_radius: float = 3.0   # kernel truncated at this many L
    alpha: float = 1.0           # how much readings may separate unaffected from burnt-out (see ObsModel.loglik)
    tau_global: float = 0.0      # tempering of a distance-free term: do all readings together favour some members (whole-fire scale)?
    min_ess: float = 50.0        # per-cell effective sample size floor (weights are flattened toward uniform below it)
    rel: RelConfig = field(default_factory=RelConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)


@dataclass
class FusedResult:
    marg: dict[str, np.ndarray]
    ens: Ensemble
    est: WindEstimate
    readings: pd.DataFrame
    rel_table: pd.DataFrame
    ess: np.ndarray
    coverage_radius: np.ndarray
    n_readings: int
    prior_marg: dict[str, np.ndarray]


def prepare_readings(df: pd.DataFrame, ens: Ensemble, model: ObsModel, cfg: RelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bias-correct and weight readings. Returns (readings with corrected value, r, offset, conflict; source-window table)."""
    if df.empty:
        return df.assign(value=[], r=[], offset=[], conflict=[]), pd.DataFrame()
    rows, cols, t = df.row.to_numpy(), df.col.to_numpy(), df.event_step.to_numpy()
    certain = prior_unaffected(ens, rows, cols, t)
    off, tab = estimate_offsets(df, certain, model, cfg)
    if not cfg.use_bias_correction:
        off_used = np.zeros(len(df))
    else:
        off_used = off
    val = apply_offset(df.thermal_value.to_numpy(), off_used)
    conf = conflicts(df, val)
    r = reliability(df, off, conf, tab, cfg)
    return df.assign(value=val, r=r, offset=off, conflict=conf), tab


def localised_weights(ens: Ensemble, rd: pd.DataFrame, model: ObsModel, cfg: FusionConfig) -> tuple[np.ndarray, np.ndarray]:
    """(M, 64, 64) weights summing to 1 over members per cell, and the per-cell effective sample size."""
    M = ens.M
    if rd.empty:
        return np.full((M, 64, 64), 1.0 / M), np.full((64, 64), float(M))
    rows, cols, t = rd.row.to_numpy(), rd.col.to_numpy(), rd.event_step.to_numpy()
    st = ens.state_at(t, rows, cols)
    src = rd.source_id.map({s: i for i, s in enumerate(SOURCES)}).to_numpy()
    ll = model.loglik(src, st, rd.value.to_numpy(), cfg.alpha) * rd.r.to_numpy()[None, :]       # (M, O)
    # distance kernel (sparse): cells x readings
    cells = np.indices((64, 64)).reshape(2, -1).T.astype(float)
    pts = np.c_[rows, cols].astype(float)
    tree_c, tree_o = cKDTree(cells), cKDTree(pts)
    D = tree_o.sparse_distance_matrix(tree_c, cfg.cutoff_radius * cfg.length, output_type="coo_matrix")
    K = sparse.coo_matrix((np.exp(-0.5 * (D.data / cfg.length) ** 2), (D.col, D.row)), shape=(4096, len(rd))).tocsr()   # cells x O
    logits = cfg.tau * (K @ ll.T).T                                                    # (M, cells)
    if cfg.tau_global > 0:
        logits = logits + cfg.tau_global * ll.sum(1)[:, None]
    logits -= logits.max(0, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(0, keepdims=True)
    ess = 1.0 / (w ** 2).sum(0)
    if cfg.min_ess > 0:                                                                # never trust fewer than min_ess members
        lam = np.clip((cfg.min_ess - ess) / cfg.min_ess, 0, 1)
        w = (1 - lam) * w + lam * (1.0 / M)
        ess = 1.0 / (w ** 2).sum(0)
    return w.reshape(M, 64, 64), ess.reshape(64, 64)


def coverage_radius(rd: pd.DataFrame, cutoff: int, window: int = 12) -> np.ndarray:
    """Distance (cells) from each cell to the nearest reading measured in the last `window` steps; large = blacked out."""
    r = rd[rd.event_step > cutoff - window]
    cells = np.indices((64, 64)).reshape(2, -1).T.astype(float)
    if r.empty:
        return np.full((64, 64), 99.0)
    d, _ = cKDTree(np.c_[r.row, r.col].astype(float)).query(cells)
    return d.reshape(64, 64)


def fuse(scenario: str, cutoff: int, model: ObsModel, cfg: FusionConfig | None = None, packets: pd.DataFrame | None = None,
         weather: pd.DataFrame | None = None, prev_affected: np.ndarray | None = None,
         prior: tuple[WindEstimate, Ensemble] | None = None) -> FusedResult:
    """packets / weather: optional replacement (already-available, already-cleaned) data for degradation experiments.
    prior: optional precomputed (wind estimate, ensemble) so parameter sweeps do not re-simulate."""
    cfg = cfg or FusionConfig()
    est, ens = prior if prior is not None else (None, None)
    if est is None:
        est = estimate_wind(scenario, cutoff, df=weather)
        ens = build_prior(est, cfg.prior)
    rd0 = available_thermal(scenario, cutoff) if packets is None else packets
    rd, tab = prepare_readings(rd0, ens, model, cfg.rel)
    w, ess = localised_weights(ens, rd, model, cfg)
    marg = enforce(marginals(ens, w), prev_affected)
    prior_m = enforce(marginals(ens), prev_affected)
    return FusedResult(marg, ens, est, rd, tab, ess, coverage_radius(rd, cutoff), len(rd), prior_m)


def burnable() -> np.ndarray:
    return load_core_env().burnable
