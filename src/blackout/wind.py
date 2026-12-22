"""Wind state estimation from weather packets available at a checkpoint (THE BLACKOUT, objective 2).

The wind field is spatially uniform in this dataset (linear fit of station residuals on x, y: R^2 <= 0.014 in all three
scenarios), so the estimate is one robust vector per step; the uncertainty comes from station disagreement (about 39 deg and
4.7 m/s per station) shrunk by the number of readings, and grows while no readings exist (carry-forward).
Only packets with available_step <= cutoff are used (fireline.data.availability), and they are cleaned after that filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fireline.sim.engine import Wind
from fireline.sim.wind_est import circ_mean_deg, clean_available_weather

STATION_DIR_SD = 39.0     # deg, per-station scatter around the common direction (measured on CAL01 packets; see docs)
STATION_SPD_SD = 4.7      # m/s


@dataclass
class WindEstimate:
    speed: np.ndarray
    deg: np.ndarray            # compass bearing the wind blows FROM
    deg_sd: np.ndarray         # 1-sigma uncertainty of the estimate (deg)
    speed_sd: np.ndarray
    n: np.ndarray              # readings contributing at each step
    cutoff: int

    def as_wind(self) -> Wind:
        return Wind(self.speed.copy(), self.deg.copy())


def _robust_dir(deg: np.ndarray) -> tuple[float, float]:
    """Circular mean after trimming the 20% farthest readings, and the robust sd of the scatter."""
    m, _ = circ_mean_deg(deg)
    r = ((deg - m + 180) % 360) - 180
    keep = np.abs(r) <= np.quantile(np.abs(r), 0.8)
    m2, _ = circ_mean_deg(deg[keep])
    r2 = ((deg - m2 + 180) % 360) - 180
    return m2, float(1.4826 * np.median(np.abs(r2)) + 1e-9)


def estimate_wind(scenario_id: str, cutoff: int, window: int = 3, df: pd.DataFrame | None = None) -> WindEstimate:
    """df: optional pre-filtered, cleaned weather (used by the degradation study); defaults to the available packets."""
    w = (clean_available_weather(scenario_id, cutoff) if df is None else df).dropna(subset=["wind_speed", "wind_from_deg"])
    T = cutoff + 1
    sp, dg, dsd, ssd, n = (np.full(T, np.nan) for _ in range(5))
    gap = 0
    for t in range(T):
        g = w[(w.event_step <= t) & (w.event_step > t - window)]
        if len(g) >= 3:
            sp[t] = float(np.median(g.wind_speed))
            dg[t], sd = _robust_dir(g.wind_from_deg.to_numpy())
            dsd[t] = max(sd, STATION_DIR_SD * 0.5) / np.sqrt(len(g))
            ssd[t] = max(STATION_SPD_SD, 1.0) / np.sqrt(len(g))
            n[t], gap = len(g), 0
        else:
            gap += 1
            n[t] = 0
    if np.isnan(sp).all():
        raise ValueError(f"no usable wind readings for {scenario_id} at cutoff {cutoff}")
    first = int(np.argmax(~np.isnan(sp)))
    for t in range(T):
        if np.isnan(sp[t]):
            src = t - 1 if t > first else first
            while np.isnan(sp[src]):
                src += 1 if t <= first else -1
            k = abs(t - src)
            sp[t], dg[t] = sp[src], dg[src]
            dsd[t] = (dsd[src] if not np.isnan(dsd[src]) else 20.0) * np.sqrt(1 + k) + 4.0 * k
            ssd[t] = (ssd[src] if not np.isnan(ssd[src]) else 2.0) * np.sqrt(1 + k)
    return WindEstimate(sp, dg, dsd, ssd, n.astype(int), cutoff)


def angdiff(a: float, b: float) -> float:
    return float(((a - b + 180) % 360) - 180)


def detect_shifts(est: WindEstimate, threshold: float = 45.0, recent: int = 3, base: int = 6, min_n: int = 6) -> list[dict]:
    """Sequential detector: the circular mean of the last `recent` steps differs from the previous `base` steps by more
    than `threshold` degrees (and both use enough readings). Returns detections with the step they refer to."""
    out, last = [], -99
    for t in range(recent + base - 1, len(est.deg)):
        a = slice(t - recent + 1, t + 1)
        b = slice(t - recent - base + 1, t - recent + 1)
        if est.n[a].sum() < min_n or est.n[b].sum() < min_n:
            continue
        ma, _ = circ_mean_deg(est.deg[a], np.maximum(est.n[a], 1).astype(float))
        mb, _ = circ_mean_deg(est.deg[b], np.maximum(est.n[b], 1).astype(float))
        d = angdiff(ma, mb)
        if abs(d) > threshold and t - last > base:
            out.append({"detected_at_event_step": t, "change_deg": d, "from_deg": mb, "to_deg": ma})
            last = t
    return out


def reference_onsets(scenario_id: str, horizon: int = 72) -> list[int]:
    """Offline reference for shift timing (uses ALL packets, so it is a description of the data, never an input to a forecast)."""
    est = estimate_wind(scenario_id, 84)
    onsets, t = [], 8
    while t < horizon - 3:
        prev, _ = circ_mean_deg(est.deg[max(t - 6, 0):t])
        nxt, _ = circ_mean_deg(est.deg[t:t + 3])
        if abs(angdiff(nxt, prev)) > 45 and abs(angdiff(est.deg[t], prev)) > 30:
            onsets.append(t)
            t += 8
        else:
            t += 1
    return onsets


def detection_lag_study(scenario_id: str, threshold: float = 45.0) -> dict:
    """For each reference shift: the first cutoff c at which the detector, using only packets available by c, flags it."""
    onsets = reference_onsets(scenario_id)
    res = []
    for o in onsets:
        found = None
        for c in range(o, min(o + 20, 80)):
            est = estimate_wind(scenario_id, c)
            hits = [h for h in detect_shifts(est, threshold) if abs(h["detected_at_event_step"] - o) <= 8]
            if hits:
                found = c
                break
        res.append({"reference_onset_step": o, "first_cutoff_that_detects": found, "lag_steps": None if found is None else found - o,
                    "lag_minutes": None if found is None else 10 * (found - o)})
    return {"scenario_id": scenario_id, "threshold_deg": threshold, "shifts": res,
            "note": "reference onsets come from all packets (offline); no ground-truth wind exists in the dataset"}
