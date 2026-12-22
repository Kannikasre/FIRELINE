"""Blackout estimation on packets the user uploaded (thermal + weather) instead of the built-in scenarios.

Same code path as the built-in scenarios: packets with available_step > cutoff are dropped BEFORE cleaning, the cleaned readings go to the
same fusion, and the observation model is the one fitted on CAL01. The grid is the 64x64 core grid; the ignition cell is supplied by the user."""
from __future__ import annotations

import threading
from typing import Any

import pandas as pd

from fireline.data import service
from fireline.data.ingest import IngestError
from fireline.data.pipeline import DEFAULT_STEPS, cell_rc, run_pipeline
from fireline.data.store import Store

from . import submission as S
from .forecast import enforce
from .fusion import FusionConfig, fuse
from .pipeline import fit_obs_model
from .prior import PriorConfig, build_prior
from .wind import detect_shifts, estimate_wind

_model_lock = threading.Lock()
_model: Any = None


def obs_model():
    global _model
    with _model_lock:
        if _model is None:
            _model = fit_obs_model(S.CHECKPOINTS)
        return _model


def _mapped(store: Store, ds_id: str, role: str):
    ds = store.get(ds_id)
    if not ds:
        raise IngestError(f"Dataset {ds_id} does not exist.")
    raw = store.table(ds_id)
    mp = store.get_mapping(ds_id) or service._mapping_dict(service.auto_mapping(raw, role)[0])
    mapping = service.validate_mapping(raw, {**mp, "role": role})
    inv = {v: k for k, v in mapping.columns.items()}
    return raw, mapping, inv


def describe(store: Store, ds_id: str, role: str) -> dict:
    raw, _, inv = _mapped(store, ds_id, role)
    out: dict = {"rows": len(raw), "mapped_fields": sorted(inv)}
    if "available_step" in inv:
        a = pd.to_numeric(raw[inv["available_step"]], errors="coerce")
        out["available_step_range"] = [int(a.min()), int(a.max())]
    else:
        out["warning"] = "No column is mapped to available_step: event_step is used as the arrival step, so delays are not modelled."
    if "scenario_id" in inv:
        out["scenarios"] = sorted(map(str, raw[inv["scenario_id"]].dropna().unique()))[:50]
    return out


def clean_available(store: Store, ds_id: str, role: str, cutoff: int, scenario_id: str | None) -> tuple[pd.DataFrame, dict]:
    raw, mapping, inv = _mapped(store, ds_id, role)
    arr_col = inv.get("available_step") or inv.get("event_step")
    if arr_col is None:
        raise IngestError(f"Map a column to available_step (or event_step) in the {role} file.")
    keep = pd.to_numeric(raw[arr_col], errors="coerce") <= cutoff
    if "scenario_id" in inv and scenario_id:
        keep &= raw[inv["scenario_id"]].astype(str) == str(scenario_id)
    sub = raw[keep]                                       # <- the no-look-ahead rule: filter first, clean afterwards
    if sub.empty:
        raise IngestError(f"No {role} packets are available by step {cutoff}.")
    res = run_pipeline(sub, mapping, DEFAULT_STEPS[role])
    df = res.df.drop(columns=["_touch"]).reset_index(drop=True)
    if "event_step" not in df:
        df["event_step"] = df["available_step"]
    if "available_step" not in df:
        df["available_step"] = df["event_step"]
    return df, {"rows_in_file": len(raw), "rows_available": len(sub), "rows_after_cleaning": len(df), "withheld_as_future": int((~keep).sum())}


def run_custom(store: Store, thermal_ds: str, weather_ds: str, scenario_id: str | None, cutoff: int, ignition: tuple[int, int]) -> dict:
    if not (0 <= ignition[0] < 64 and 0 <= ignition[1] < 64):
        raise IngestError("Ignition row and column must be 0-63.")
    th, th_info = clean_available(store, thermal_ds, "thermal", cutoff, scenario_id)
    wx, wx_info = clean_available(store, weather_ds, "weather", cutoff, scenario_id)
    rc = cell_rc(th)
    if rc is None:
        raise IngestError("The thermal file needs a cell_id column, or x_m and y_m, to place readings on the grid.")
    th["row"], th["col"] = rc
    th = th.dropna(subset=["row", "col", "thermal_value"]).copy()
    th["row"], th["col"] = th.row.astype(int), th.col.astype(int)
    th["cell_id"] = "C" + (th.row * 64 + th.col).astype(str).str.zfill(4)
    th["lat"] = th.available_step - th.event_step
    if "quality_hint" not in th:
        th["quality_hint"] = 0.8
    th["quality_hint"] = th.quality_hint.fillna(0.8)
    th["thermal_unit"] = "fraction"
    th = th.reset_index(drop=True)
    wx = wx.dropna(subset=["wind_speed", "wind_from_deg"])
    if wx.empty:
        raise IngestError("No usable wind readings after cleaning.")
    cfg = FusionConfig(prior=PriorConfig(ignition=ignition))
    est = estimate_wind("UPLOAD", cutoff, df=wx)
    ens = build_prior(est, cfg.prior)
    r = fuse("UPLOAD", cutoff, obs_model(), cfg, packets=th, prior=(est, ens))
    m = enforce(r.marg, None)
    lay = {"p_burning_now": m["burning"], "p_affected_now": m["affected"], "p_new_affected_3": m["new3"], "p_new_affected_6": m["new6"]}
    v = th.thermal_value.to_numpy()
    last = th.event_step.to_numpy() >= cutoff - 2
    return {"layers": lay, "expected": {k: float(a.sum()) for k, a in lay.items()},
            "wind": {"speed": est.speed.tolist(), "deg": est.deg.tolist(), "deg_sd": est.deg_sd.tolist(), "shifts_detected": detect_shifts(est, 45.0)},
            "sensors": {"n_packets_available": len(th), "rule": f"only packets with available_step <= {cutoff}",
                        "recent": [{"cell": int(a * 64 + b), "v": round(float(x), 3), "src": str(s)}
                                   for a, b, x, s in zip(th.row[last], th.col[last], v[last], th.source_id[last], strict=True)][:2500]},
            "cleaning": {"thermal": th_info, "weather": wx_info}, "ignition": list(ignition),
            "caveat": "Observation model fitted on CAL01; the physics prior uses your ignition cell and the core terrain. Accuracy on your data is unknown."}
