"""Phase 0 inventory of the Blackout dataset. Writes reports/inventory/blackout.json.

Run: python scripts/inventory_blackout.py [data/raw/blackout]
Every number in docs/DATA.md for this dataset comes from this script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "blackout"
OUT = ROOT / "reports" / "inventory"
SENTINELS = [-999, -999.0, 255, -1, 9999]


def profile(df: pd.DataFrame) -> dict:
    cols = {}
    for c in df.columns:
        s = df[c]
        info = {"dtype": str(s.dtype), "nulls": int(s.isna().sum()), "unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            v = s.dropna()
            info.update(
                min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                sentinel_m999=int((v == -999).sum()),
            )
        else:
            info["examples"] = [str(x) for x in s.dropna().unique()[:6]]
        cols[c] = info
    return {"rows": len(df), "full_row_duplicates": int(df.duplicated().sum()), "columns": cols}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in SRC.rglob("*.csv"))
    report: dict = {"files": {}}
    for p in files:
        rel = p.relative_to(SRC).as_posix()
        df = pd.read_csv(p)
        report["files"][rel] = {"bytes": p.stat().st_size, **profile(df)}
    d = {rel: pd.read_csv(SRC / rel) for rel in report["files"]}

    chk: dict = {}
    cat, cps = d["scenario_catalog.csv"], d["checkpoints.csv"]
    chk["scenario_catalog"] = cat.to_dict("records")
    chk["checkpoints"] = cps.to_dict("records")
    chk["sensor_sources"] = d["sensor_sources.csv"].to_dict("records")

    th, wx = d["thermal_packets.csv"], d["weather_packets.csv"]
    chk["thermal_by_scenario_source"] = th.groupby(["scenario_id", "source_id"]).size().unstack(fill_value=0).to_dict("index")
    id_col = [c for c in th.columns if c == "packet_id"]
    if id_col:
        chk["thermal_dup_packet_ids"] = int(th[id_col[0]].duplicated().sum())
    for name, frame in (("thermal", th), ("weather", wx)):
        if {"event_step", "available_step"} <= set(frame.columns):
            lat = frame["available_step"] - frame["event_step"]
            chk[f"{name}_latency"] = {"min": int(lat.min()), "max": int(lat.max()), "negative": int((lat < 0).sum())}
    for c in th.columns:
        if th[c].dtype == object and th[c].nunique() < 12:
            chk[f"thermal_values_{c}"] = th[c].value_counts(dropna=False).to_dict()
    for c in wx.columns:
        if wx[c].dtype == object and wx[c].nunique() < 12:
            chk[f"weather_values_{c}"] = wx[c].value_counts(dropna=False).to_dict()

    tr = d["core_reference/terrain.csv"]
    chk["terrain_cell_dups"] = int(tr.duplicated(subset=[tr.columns[0]]).sum()) if tr.columns[0].startswith("cell") else None
    for c in tr.columns:
        if tr[c].dtype == object and tr[c].nunique() < 12:
            chk[f"terrain_values_{c}"] = tr[c].value_counts(dropna=False).to_dict()

    ht = d["core_reference/historical_transitions.csv"]
    tgt = [c for c in ht.columns if "ignited" in c]
    if tgt:
        chk["transitions_positive_rate"] = float(ht[tgt[0]].mean())
    sc = [c for c in ht.columns if "scenario" in c]
    if sc:
        chk["transitions_scenarios"] = int(ht[sc[0]].nunique())

    ct = d["calibration_truth.csv"]
    chk["truth_columns"] = list(ct.columns)
    report["checks"] = chk
    (OUT / "blackout.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for rel, f in report["files"].items():
        print(f"{rel}: rows={f['rows']} dupRows={f['full_row_duplicates']} cols={list(f['columns'])}")


if __name__ == "__main__":
    main()
