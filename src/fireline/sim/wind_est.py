"""Causal wind schedule from weather packets (Phase 2 baseline estimator; Phase 3 adds spatial IDW and shift detection).

Only packets with available_step <= cutoff are used, and they are cleaned AFTER that filter, so nothing from later
leaks in through interpolation. Per step t: median speed and circular-mean direction over valid station readings with
event_step in (t - window, t]; carry forward across empty windows; back-fill the start from the first reading.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from fireline.data import service
from fireline.data.availability import available_packets
from fireline.data.pipeline import DEFAULT_STEPS, run_pipeline

from .engine import Wind


@lru_cache(maxsize=1)
def _raw_weather() -> pd.DataFrame:
    service.ensure_blackout_raw()
    return pd.read_csv(service.RAW_BLACKOUT / "weather_packets.csv")


@lru_cache(maxsize=64)
def clean_available_weather(scenario_id: str, cutoff: int) -> pd.DataFrame:
    raw = _raw_weather()
    av = available_packets(raw, cutoff, scenario_id)
    m, _ = service.auto_mapping(av, "weather")
    res = run_pipeline(av, m, DEFAULT_STEPS["weather"])
    return res.df.drop(columns=["_touch"])


def circ_mean_deg(deg: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """(mean bearing in degrees, resultant length 0..1)."""
    r = np.deg2rad(deg)
    w = np.ones_like(r) if w is None else w
    s, c = (w * np.sin(r)).sum() / w.sum(), (w * np.cos(r)).sum() / w.sum()
    return float(np.rad2deg(np.arctan2(s, c)) % 360), float(np.hypot(s, c))


def wind_schedule(scenario_id: str, cutoff: int, steps: int | None = None, window: int = 3) -> tuple[Wind, pd.DataFrame]:
    df = clean_available_weather(scenario_id, cutoff).dropna(subset=["wind_speed", "wind_from_deg"])
    steps = steps or cutoff
    sp = np.full(steps + 1, np.nan)
    dg = np.full(steps + 1, np.nan)
    n = np.zeros(steps + 1, dtype=int)
    for t in range(steps + 1):
        w = df[(df.event_step <= t) & (df.event_step > t - window)]
        if len(w):
            sp[t], n[t] = float(np.median(w.wind_speed)), len(w)
            dg[t] = circ_mean_deg(w.wind_from_deg.to_numpy())[0]
    for a in (sp, dg):  # carry forward, then back-fill the start
        s = pd.Series(a)
        a[:] = s.ffill().bfill().to_numpy()
    if np.isnan(sp).any():
        raise ValueError(f"no usable wind readings for {scenario_id} at cutoff {cutoff}")
    info = pd.DataFrame({"step": np.arange(steps + 1), "speed_ms": sp, "from_deg": dg, "n_readings": n})
    return Wind(sp, dg), info


def clean_weather_frame(raw_available: pd.DataFrame) -> pd.DataFrame:
    """Clean an already availability-filtered weather frame (used by degradation experiments)."""
    m, _ = service.auto_mapping(raw_available, "weather")
    return run_pipeline(raw_available, m, DEFAULT_STEPS["weather"]).df.drop(columns=["_touch"])
