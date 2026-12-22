"""High-level operations behind the Data page. Pure functions over a Store; no HTTP here, so tests call them directly."""
from __future__ import annotations

import json
import time
import zipfile

import numpy as np
import pandas as pd

from fireline.core.config import ROOT

from . import ingest
from .availability import available_packets
from .detect import _unit_column, analyse
from .features import idw, terrain_features
from .ingest import IngestError
from .jobs import JobManager
from .pipeline import DEFAULT_STEPS, STEPS, StepConfig, cell_rc, run_pipeline
from .profile import profile_table
from .schema import FIELDS, ROLES, Mapping
from .store import Store

RAW_BLACKOUT = ROOT / "data" / "raw" / "blackout"
BLACKOUT_ZIP = ROOT / "wildfire datasets" / "PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip"
BUILTIN = {  # file -> (id, role, display name)
    "core_reference/terrain.csv": ("bo-terrain", "terrain", "Terrain (core)"),
    "core_reference/weather.csv": ("bo-weather-ref", "weather", "Reference weather (core)"),
    "core_reference/historical_transitions.csv": ("bo-transitions", "transitions", "Ignition transitions (core)"),
    "core_reference/resources.csv": ("bo-resources", "resources", "Firefighting units (core)"),
    "thermal_packets.csv": ("bo-thermal", "thermal", "Thermal packets (Blackout)"),
    "weather_packets.csv": ("bo-weather", "weather", "Weather packets (Blackout)"),
    "calibration_truth.csv": ("bo-truth", "truth", "CAL01 ground truth"),
}
UNIT_COLS = {"wind_speed": ("speed_unit", "wind_speed_unit", "unit"), "elevation": ("elevation_unit", "elev_unit", "unit"),
             "thermal_value": ("thermal_unit", "unit")}


def ensure_blackout_raw() -> bool:
    if RAW_BLACKOUT.exists() and (RAW_BLACKOUT / "thermal_packets.csv").exists():
        return True
    if not BLACKOUT_ZIP.exists():
        return False
    RAW_BLACKOUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BLACKOUT_ZIP) as zf:
        for i in zf.infolist():
            if not (RAW_BLACKOUT / i.filename).resolve().is_relative_to(RAW_BLACKOUT.resolve()):
                raise IngestError(f"unsafe path in archive: {i.filename}")
        zf.extractall(RAW_BLACKOUT)
    return True


def register_builtin(store: Store) -> list[str]:
    if not ensure_blackout_raw():
        return []
    ids = []
    for rel, (ds_id, role, name) in BUILTIN.items():
        if store.get(ds_id):
            ids.append(ds_id)
            continue
        p = RAW_BLACKOUT / rel
        df = pd.read_csv(p)
        store.add_dataset(name, "builtin", df, "delimited", p.stat().st_size, role=role, ds_id=ds_id,
                          tags=["REAL-SYNTHETIC-BENCHMARK", "blackout"], meta={"source_file": rel})
        _finalise(store, ds_id)
        ids.append(ds_id)
    return ids


def auto_mapping(df: pd.DataFrame, role: str | None = None) -> tuple[Mapping, dict]:
    a = analyse(df)
    role = role or a["role"]["role"] or "terrain"
    cols = {s["column"]: s["field"] for s in a["suggestions"] if s["field"] and s["confidence"] >= 0.5}
    m = Mapping(role, cols, {}, {})
    for s in a["suggestions"]:
        f = s["field"]
        if f not in cols.values() or f is None:
            continue
        if s["unit"] == "per-row" and f in UNIT_COLS:
            uc = _unit_column(df, *UNIT_COLS[f])
            if uc:
                m.unit_columns[f] = uc
        elif s["unit"]:
            m.units[f] = s["unit"]
    return m, a


def _mapping_dict(m: Mapping) -> dict:
    return {"role": m.role, "columns": m.columns, "units": m.units, "unit_columns": m.unit_columns}


def _finalise(store: Store, ds_id: str) -> None:
    df = store.table(ds_id)
    ds = store.get(ds_id)
    m, _ = auto_mapping(df, ds.get("role"))
    store.set_mapping(ds_id, _mapping_dict(m))
    prof = profile_table(df, m.columns)
    store.update(ds_id, role=m.role if not ds.get("role") else ds["role"], quality=prof["quality_score"], status="profiled")


# ---------------------------------------------------------------- upload
def ingest_upload(store: Store, filename: str, raw: bytes, delimiter: str | None = None) -> list[dict]:
    """Store an uploaded file (or every table in an archive). Returns the created dataset summaries."""
    name = ingest.safe_name(filename)
    if len(raw) > ingest.MAX_UPLOAD_BYTES:
        raise IngestError(f"File is {len(raw) / 1e6:.0f} MB; the limit is {ingest.MAX_UPLOAD_BYTES // 2**20} MB.")
    if not raw:
        raise IngestError("The file is empty.")
    created, warnings = [], []
    if raw[:4] == b"PK\x03\x04" and not name.lower().endswith((".xlsx", ".xlsm")):
        tables, warnings = ingest.read_archive(raw)
        parts = [(f"{name} / {m}", r, len(raw) // max(len(tables), 1)) for m, r in tables.items()]
        tags = ["archive", name]
    else:
        parts = [(name, ingest.read_bytes(name, raw, delimiter), len(raw))]
        tags = []
    for label, r, size in parts:
        ds_id = store.add_dataset(label, "uploaded", r.df, r.fmt, size, original=(name, raw) if len(parts) == 1 else None,
                                  tags=["UPLOADED", *tags], meta={"notes": r.notes + warnings, "encoding": r.encoding, "delimiter": r.delimiter})
        _finalise(store, ds_id)
        created.append(store.get(ds_id))
    return created


def dataset_detail(store: Store, ds_id: str, preview_rows: int = 30) -> dict:
    ds = store.get(ds_id)
    if not ds:
        raise KeyError(ds_id)
    df = store.table(ds_id)
    mp = store.get_mapping(ds_id) or _mapping_dict(auto_mapping(df, ds["role"])[0])
    a = analyse(df)
    return {"dataset": ds, "mapping": mp, "detection": a, "profile": profile_table(df, mp["columns"]),
            "preview": json.loads(df.head(preview_rows).to_json(orient="split", index=False)),
            "default_pipeline": [{"name": s.name, "enabled": s.enabled, "params": s.params, "doc": STEPS[s.name][1]}
                                 for s in DEFAULT_STEPS.get(mp["role"], DEFAULT_STEPS["terrain"])],
            "available_steps": {k: v[1] for k, v in STEPS.items()}, "runs": store.runs_for(ds_id),
            "canonical_fields": {r: s for r, s in ROLES.items()}}


def validate_mapping(df: pd.DataFrame, body: dict) -> Mapping:
    role = body.get("role")
    if role not in ROLES:
        raise IngestError(f"Unknown role '{role}'. Choose one of: {', '.join(ROLES)}.")
    cols = body.get("columns", {})
    bad = [c for c in cols if c not in df.columns]
    if bad:
        raise IngestError(f"Columns not in the file: {bad}")
    unknown = [f for f in cols.values() if f not in FIELDS]
    if unknown:
        raise IngestError(f"Unknown fields: {unknown}")
    if len(set(cols.values())) != len(cols):
        raise IngestError("Two columns are mapped to the same field.")
    return Mapping(role, cols, body.get("units", {}), body.get("unit_columns", {}))


# ---------------------------------------------------------------- cleaning
def steps_from_json(items: list[dict] | None, role: str) -> list[StepConfig]:
    if not items:
        return DEFAULT_STEPS[role]
    out = []
    for it in items:
        if it["name"] not in STEPS:
            raise IngestError(f"Unknown cleaning step '{it['name']}'.")
        out.append(StepConfig(it["name"], bool(it.get("enabled", True)), dict(it.get("params", {}))))
    return out


def start_clean(store: Store, jobs: JobManager, ds_id: str, step_items: list[dict] | None = None,
                checkpoint: dict | None = None) -> str:
    """checkpoint={'scenario_id':..,'cutoff_step':..}: clean only packets available at that step (no look-ahead)."""
    ds = store.get(ds_id)
    if not ds:
        raise KeyError(ds_id)
    mp = store.get_mapping(ds_id)
    df = store.table(ds_id)
    mapping = validate_mapping(df, mp)
    steps = steps_from_json(step_items, mapping.role)
    rid = store.new_run(ds_id, {"steps": [{"name": s.name, "enabled": s.enabled, "params": s.params} for s in steps],
                                "mapping": mp, "checkpoint": checkpoint})

    def work(progress):
        t0 = time.perf_counter()
        progress(0.02, "loading")
        raw = store.table(ds_id)
        if checkpoint:
            m2 = Mapping(mapping.role, mapping.columns, mapping.units, mapping.unit_columns)
            inv = {v: k for k, v in m2.columns.items()}
            if "available_step" not in inv:
                raise IngestError("Checkpoint filtering needs a column mapped to available_step.")
            tmp = raw.rename(columns={inv["available_step"]: "available_step"})
            if "scenario_id" in inv:
                tmp = tmp.rename(columns={inv["scenario_id"]: "scenario_id"})
            sub = available_packets(tmp, int(checkpoint["cutoff_step"]), checkpoint.get("scenario_id") if "scenario_id" in tmp else None)
            raw = sub.rename(columns={"available_step": inv["available_step"], "scenario_id": inv.get("scenario_id", "scenario_id")})
        before_prof = profile_table(raw, mapping.columns)
        m = Mapping(mapping.role, dict(mapping.columns), dict(mapping.units), dict(mapping.unit_columns))
        res = run_pipeline(raw, m, steps, lambda i, n, name: progress(0.1 + 0.7 * i / max(n, 1), name))
        progress(0.85, "profiling result")
        out_cols = [c for c in res.df.columns if c != "_touch"]
        after_prof = profile_table(res.df[out_cols], {c: c for c in res.df.columns if c in FIELDS})
        d = store.run_dir(rid)
        res.df.to_csv(d / "cleaned.csv.gz", index=False)
        (d / "layers.json").write_text(json.dumps(res.layers))
        touch = None
        rc = cell_rc(res.df)
        if rc is not None:
            ok = rc[0].notna() & rc[1].notna() & (res.df["_touch"] > 0)
            g = np.zeros((64, 64), dtype=int)
            np.add.at(g, (rc[0][ok].astype(int), rc[1][ok].astype(int)), 1)
            touch = g.ravel().tolist()
        progress(0.95, "writing report")
        return {"log": res.log, "steps": res.steps, "before": _slim(before_prof), "after": _slim(after_prof),
                "rows_before": len(raw), "rows_after": len(res.df), "layers": sorted(res.layers),
                "changed_cells_map": touch, "seconds": round(time.perf_counter() - t0, 3),
                "checkpoint": checkpoint, "lineage": {"dataset": ds_id, "dataset_name": ds["name"], "mapping": mp,
                                                      "steps": [s.name for s in steps if s.enabled]}}

    jobs.submit(rid, work)
    return rid


def _slim(p: dict) -> dict:
    keep = {k: v for k, v in p.items() if k not in ("column_stats", "missingness")}
    keep["columns_summary"] = {c: {k: s.get(k) for k in ("missing", "unique", "min", "max", "mean", "sentinels", "impossible", "hist")}
                               for c, s in p["column_stats"].items()}
    keep["missingness"] = p["missingness"]
    return keep


def run_table(store: Store, rid: str) -> pd.DataFrame:
    return pd.read_csv(store.run_dir(rid) / "cleaned.csv.gz", low_memory=False)


def run_layers(store: Store, rid: str) -> dict:
    return json.loads((store.run_dir(rid) / "layers.json").read_text())


# ---------------------------------------------------------------- integration
def build_environment(store: Store, terrain_run: str, weather_run: str | None = None, scenario_id: str | None = None,
                      step: int | None = None, window: int = 6) -> dict:
    """Merge a cleaned terrain run (and optionally cleaned weather) onto the shared 64x64 grid and time axis."""
    layers = run_layers(store, terrain_run)
    need = ("elevation", "fuel_density", "fuel_moisture", "land_cover_code")
    miss = [k for k in need if k not in layers]
    if miss:
        raise IngestError(f"The terrain run has no grid layers for {miss}. Enable the 'resample_grid' step and map those fields.")
    arr = {k: np.array([[np.nan if v is None else v for v in row] for row in layers[k]]) for k in need}
    if np.isnan(arr["elevation"]).any():
        raise IngestError("Elevation has gaps; cannot build a terrain surface. Enable imputation or provide full coverage.")
    feats = terrain_features(arr["elevation"])
    env: dict = {"elevation": arr["elevation"], "fuel_density": arr["fuel_density"], "fuel_moisture": arr["fuel_moisture"],
                 "land_cover_code": arr["land_cover_code"], **feats}
    lineage = {k: {"run": terrain_run, "kind": "cleaned terrain"} for k in need}
    lineage.update({k: {"run": terrain_run, "kind": "derived from elevation (np.gradient, 100 m)"} for k in feats})
    imputed = {k: layers[f"{k}__imputed"] for k in need if f"{k}__imputed" in layers}
    wind = None
    if weather_run:
        w = run_table(store, weather_run)
        if scenario_id and "scenario_id" in w:
            w = w[w["scenario_id"] == scenario_id]
        tcol = "event_step" if "event_step" in w else None
        if step is not None and tcol:
            w = w[(w[tcol] <= step) & (w[tcol] > step - window)]
        w = w.dropna(subset=["wind_speed", "wind_from_deg", "x_m", "y_m"])
        if len(w):
            if tcol:
                w = w.sort_values(tcol).groupby("station_id").tail(1)
            rad = np.deg2rad(w["wind_from_deg"].to_numpy())
            u, v = -w["wind_speed"].to_numpy() * np.sin(rad), -w["wind_speed"].to_numpy() * np.cos(rad)  # toward vector (east, north)
            pts = np.c_[(w["y_m"] // 100).to_numpy(), (w["x_m"] // 100).to_numpy()]
            env["wind_u"], env["wind_v"] = idw(pts, u), idw(pts, v)
            lineage["wind_u"] = lineage["wind_v"] = {"run": weather_run, "kind": f"IDW of {len(w)} station readings", "step": step}
            wind = {"stations": len(w), "mean_speed_ms": float(w["wind_speed"].mean()),
                    "mean_from_deg": float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)}
    return {"shape": [64, 64], "layers": {k: np.round(v, 4).tolist() if not np.isnan(v).any() else
                                          [[None if np.isnan(x) else round(float(x), 4) for x in r] for r in v] for k, v in env.items()},
            "imputed_counts": {k: int(np.sum(np.array(v) > 0)) for k, v in imputed.items()},
            "lineage": lineage, "wind": wind,
            "stylisation_note": "Elevation is exaggerated and vegetation drawn as instances in the 3D view; underlying layers are data."}


def packets_view(store: Store, ds_id: str, scenario_id: str, cutoff: int) -> dict:
    """Exactly which packets exist at `cutoff` (arrival-based), for the 'what could we know' view."""
    df = store.table(ds_id)
    mp = store.get_mapping(ds_id) or {}
    inv = {v: k for k, v in mp.get("columns", {}).items()}
    for f in ("available_step", "event_step", "scenario_id"):
        if f not in inv:
            raise IngestError(f"Column mapped to '{f}' is required for the checkpoint view.")
    t = df.rename(columns={inv[f]: f for f in ("available_step", "event_step", "scenario_id")})
    full = t[t["scenario_id"] == scenario_id]
    av = available_packets(t, cutoff, scenario_id)
    held = len(full) - len(av)
    src = inv.get("source_id") or inv.get("station_id")
    by_src = av.groupby(src).size().to_dict() if src in av else {}
    late = full[(full["event_step"] <= cutoff) & (full["available_step"] > cutoff)]
    return {"scenario_id": scenario_id, "cutoff_step": cutoff, "available": len(av), "withheld_future_or_late": int(held),
            "measured_before_cutoff_but_arrived_late": len(late), "by_source": {str(k): int(v) for k, v in by_src.items()},
            "max_available_step": int(av["available_step"].max()) if len(av) else None}
