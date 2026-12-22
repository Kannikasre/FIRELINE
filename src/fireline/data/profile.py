"""Live profiling of a table. All numbers are computed from the data passed in.

Quality score (0-100), defined once here and in docs/DATA_QUALITY.md:
    1 - min(1, missing_cell_share + sentinel_cell_share + impossible_cell_share + duplicate_row_share)
where shares are over all cells (rows x mapped numeric columns) or rows (duplicates).
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd

from .schema import FIELDS, SENTINEL_STR, SENTINELS_NUM

GRID = 64
# Fields whose unit may still be mixed in a raw file: judge them against the widest legal range over all accepted units
# (thermal in percent, speed in km/h, elevation in feet), so valid values in another unit are not called impossible.
LOOSE_HI = {"thermal_value": (0, 100.0), "wind_speed": (0, 70 * 3.6), "elevation": (-500, 9000 / 0.3048)}


def _is_sentinel_num(v: pd.Series) -> pd.Series:
    return v.isin(SENTINELS_NUM)


def column_stats(s: pd.Series, canonical: str | None = None) -> dict:
    n = len(s)
    out: dict = {"dtype": str(s.dtype), "n": n}
    is_str = s.dtype == object or str(s.dtype).startswith("str")
    as_num = pd.to_numeric(s, errors="coerce")
    if is_str:
        low = s.astype("string").str.strip().str.lower()
        str_missing = low.isin(SENTINEL_STR) | s.isna()
        numeric_share = float(as_num.notna().sum() / max((~str_missing).sum(), 1))
    else:
        str_missing = s.isna()
        numeric_share = 1.0 if pd.api.types.is_numeric_dtype(s) else 0.0
    out["missing"] = int(str_missing.sum())
    out["unique"] = int(s.nunique(dropna=True))
    if numeric_share > 0.9:
        v = as_num.dropna()
        sent = _is_sentinel_num(v)
        out["sentinels"] = {str(k): int(c) for k, c in v[sent].value_counts().items()}
        vv = v[~sent]
        if len(vv):
            q1, med, q3 = np.percentile(vv, [25, 50, 75])
            iqr = q3 - q1
            out.update(kind="numeric", min=float(vv.min()), max=float(vv.max()), mean=float(vv.mean()),
                       std=float(vv.std()) if len(vv) > 1 else 0.0, median=float(med),
                       outliers_iqr=int(((vv < q1 - 3 * iqr) | (vv > q3 + 3 * iqr)).sum()) if iqr > 0 else 0)
            h, edges = np.histogram(vv, bins=24)
            out["hist"] = {"counts": h.tolist(), "edges": [float(e) for e in edges]}
        else:
            out["kind"] = "numeric"
        if canonical in FIELDS and FIELDS[canonical].kind == "num":
            f = FIELDS[canonical]
            lo, hi = f.lo, LOOSE_HI.get(canonical, (None, f.hi))[1] if canonical in LOOSE_HI else f.hi
            bad = pd.Series(False, index=vv.index)
            if lo is not None:
                bad |= vv < lo
            if hi is not None:
                bad |= vv > hi
            out["impossible"] = int(bad.sum())
            out["valid_range"] = [lo, hi]
    else:
        out["kind"] = "text"
        out["top"] = {str(k): int(c) for k, c in s.astype("string").value_counts().head(8).items()}
        out["sentinels"] = {}
        out["impossible"] = 0
    return out


def missingness_heatmap(df: pd.DataFrame, bins: int = 24) -> dict:
    """Share of missing/sentinel cells per column per block of rows (row-order drift is visible)."""
    n = len(df)
    edges = np.linspace(0, n, min(bins, max(n, 1)) + 1).astype(int)
    z = []
    for c in df.columns:
        s = df[c]
        as_num = pd.to_numeric(s, errors="coerce")
        bad = s.isna() | as_num.isin(SENTINELS_NUM)
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            bad |= s.astype("string").str.strip().str.lower().isin(SENTINEL_STR).fillna(False)
        arr = bad.to_numpy()
        z.append([float(arr[a:b].mean()) if b > a else 0.0 for a, b in pairwise(edges)])
    return {"columns": list(df.columns), "row_edges": edges.tolist(), "z": z}


def spatial_coverage(df: pd.DataFrame, cols: dict[str, str]) -> dict | None:
    """Count of records per 64x64 grid cell. cols maps canonical -> file column."""
    rc = None
    if "cell_id" in cols:
        ids = df[cols["cell_id"]].astype("string").str.extract(r"^[Cc]?(\d+)$")[0].astype(float)
        ok = ids.between(0, GRID * GRID - 1)
        idx = ids[ok].astype(int)
        rc = (idx // GRID, idx % GRID)
    elif "x_m" in cols and "y_m" in cols:
        x = pd.to_numeric(df[cols["x_m"]], errors="coerce") // 100
        y = pd.to_numeric(df[cols["y_m"]], errors="coerce") // 100
        ok = x.between(0, GRID - 1) & y.between(0, GRID - 1)
        rc = (y[ok].astype(int), x[ok].astype(int))
    mode = "grid"
    if rc is None and "lat" in cols and "lon" in cols:
        la, lo = (pd.to_numeric(df[cols[k]], errors="coerce") for k in ("lat", "lon"))
        ok = la.notna() & lo.notna()
        if ok.sum() == 0:
            return None
        la, lo = la[ok], lo[ok]
        r = ((la - la.min()) / max(la.max() - la.min(), 1e-12) * (GRID - 1)).round().astype(int)
        c = ((lo - lo.min()) / max(lo.max() - lo.min(), 1e-12) * (GRID - 1)).round().astype(int)
        rc, mode = (r, c), "bbox-normalised lat/lon (not georeferenced to the 100 m grid)"
    if rc is None:
        return None
    counts = np.zeros((GRID, GRID), dtype=np.int64)
    np.add.at(counts, (rc[0].to_numpy(), rc[1].to_numpy()), 1)
    return {"mode": mode, "counts": counts.ravel().tolist(), "cells_with_data": int((counts > 0).sum()),
            "coverage": float((counts > 0).mean())}


def profile_table(df: pd.DataFrame, mapping: dict[str, str] | None = None) -> dict:
    """mapping: file column -> canonical field."""
    mapping = mapping or {}
    cols = {c: column_stats(df[c], mapping.get(c)) for c in df.columns}
    n = len(df)
    cells = max(n * len(df.columns), 1)
    miss = sum(c["missing"] for c in cols.values())
    sent = sum(sum(c.get("sentinels", {}).values()) for c in cols.values())
    imp = sum(c.get("impossible", 0) for c in cols.values())
    dup_rows = int(df.duplicated().sum()) if n else 0
    penalty = miss / cells + sent / cells + imp / cells + dup_rows / max(n, 1)
    inv = {v: k for k, v in mapping.items()}
    return {
        "rows": n, "columns": len(df.columns), "duplicate_rows": dup_rows,
        "missing_cells": int(miss), "sentinel_cells": int(sent), "impossible_cells": int(imp),
        "quality_score": round(100 * (1 - min(1.0, penalty)), 1),
        "column_stats": cols,
        "missingness": missingness_heatmap(df),
        "spatial": spatial_coverage(df, inv),
    }
