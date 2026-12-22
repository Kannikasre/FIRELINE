"""Orchestration: cached priors, the two-stage observation-model fit, and running a scenario through all checkpoints."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle

import pandas as pd

from fireline.core.config import ROOT

from . import obs
from . import submission as S
from .forecast import enforce, marginals
from .fusion import FusedResult, FusionConfig, fuse
from .prior import Ensemble, PriorConfig, build_prior
from .reliability import RelConfig, estimate_offsets, prior_unaffected
from .wind import WindEstimate, estimate_wind

CACHE = ROOT / "data" / "cache"


def get_prior(scenario: str, cutoff: int, cfg: PriorConfig, tag: str = "", weather: pd.DataFrame | None = None) -> tuple[WindEstimate, Ensemble]:
    """Prior ensemble, cached on disk (keyed by scenario, cutoff, PriorConfig, tag, code of the calibrated params)."""
    from .prior import base_params
    cfg_d = dataclasses.asdict(cfg)
    if tuple(cfg_d.get("ignition", ())) == (31, 31):
        cfg_d.pop("ignition", None)                       # keeps cache keys of the CAL01/BLIND runs unchanged
    key = hashlib.sha1(json.dumps([scenario, cutoff, cfg_d, tag, dataclasses.asdict(base_params())], sort_keys=True, default=str).encode()).hexdigest()[:16]
    f = CACHE / f"prior_{key}.pkl"
    if weather is None and f.exists():
        return pickle.loads(f.read_bytes())
    est = estimate_wind(scenario, cutoff, df=weather)
    ens = build_prior(est, cfg)
    if weather is None or tag:
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps((est, ens)))
    return est, ens


def fit_obs_model(allowed: list[int], rel: RelConfig | None = None, prior_cfg: PriorConfig | None = None) -> obs.ObsModel:
    """Two-stage fit on CAL01: baselines from labelled unaffected readings, online-style offsets, then densities on corrected readings."""
    rel = rel or RelConfig()
    cal = obs.available_thermal("CAL01", 72)
    m0 = obs.fit(cal, allowed, None)
    _, ens = get_prior("CAL01", 72, prior_cfg or PriorConfig())
    certain = prior_unaffected(ens, cal.row.to_numpy(), cal.col.to_numpy(), cal.event_step.to_numpy())
    off, _ = estimate_offsets(cal, certain, m0, rel)
    m1 = obs.fit(cal, allowed, off if rel.use_bias_correction else None)
    m1.baseline, m1.spread0 = m0.baseline, m0.spread0
    return m1


def run_scenario(scenario: str, model: obs.ObsModel, cfg: FusionConfig, use_fusion: bool = True, tag: str = "") -> dict[int, FusedResult]:
    out: dict[int, FusedResult] = {}
    prev = None
    for c in S.CHECKPOINTS:
        r = fuse(scenario, c, model, cfg, prior=get_prior(scenario, c, cfg.prior, tag), prev_affected=prev)
        if not use_fusion:
            r.marg = r.prior_marg
        prev = r.marg["affected"]
        out[c] = r
    return out


def to_frame(scenario: str, res: dict[int, FusedResult]) -> pd.DataFrame:
    return pd.concat([S.frame(scenario, c, r.marg["burning"], r.marg["affected"], r.marg["new3"], r.marg["new6"]) for c, r in res.items()], ignore_index=True)


def prior_frame(scenario: str, cfg: PriorConfig, tag: str = "") -> pd.DataFrame:
    frames, prev = [], None
    for c in S.CHECKPOINTS:
        _, ens = get_prior(scenario, c, cfg, tag)
        m = enforce(marginals(ens), prev)
        prev = m["affected"]
        frames.append(S.frame(scenario, c, m["burning"], m["affected"], m["new3"], m["new6"]))
    return pd.concat(frames, ignore_index=True)
