"""FPA-FOD (US fire occurrence records, 1992-2015) loading, cleaning and splits.

Real data. Records are point ignitions with final size; they carry no weather,
terrain or fuel. Splits are by discovery year (never random).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "wildfire datasets" / "FPA_FOD_20170508.sqlite"
COLS = ["FOD_ID", "FIRE_YEAR", "DISCOVERY_DATE", "DISCOVERY_DOY", "DISCOVERY_TIME", "STAT_CAUSE_DESCR", "CONT_DATE",
        "FIRE_SIZE", "FIRE_SIZE_CLASS", "LATITUDE", "LONGITUDE", "OWNER_DESCR", "STATE"]
ACRE_HA = 0.40468564224
LARGE_ACRES = 100.0           # size classes D to G
TRAIN_YEARS = (1992, 2009)    # 18 years
VALID_YEARS = (2010, 2012)    # 3 years, for model selection only
TEST_YEARS = (2013, 2015)     # 3 years, touched once at the end


def load_raw(db: Path = DB) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(f"select {','.join(COLS)} from Fires", con)
    finally:
        con.close()


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Returns the cleaned frame and a quality report (counts of everything dropped or missing)."""
    q: dict = {"rows_raw": int(len(df))}
    q["missing"] = {c: int(df[c].isna().sum()) for c in df.columns}
    q["duplicate_fod_id"] = int(df["FOD_ID"].duplicated().sum())
    bad_geo = ~(df.LATITUDE.between(17, 72) & df.LONGITUDE.between(-180, -64))
    bad_size = ~(df.FIRE_SIZE > 0)
    q["dropped_bad_geo"] = int(bad_geo.sum())
    q["dropped_nonpositive_size"] = int(bad_size.sum())
    d = df[~bad_geo & ~bad_size].copy()
    # DISCOVERY_DATE is a Julian day number
    d["date"] = pd.to_datetime(d.DISCOVERY_DATE - 2440587.5, unit="D", origin="unix").dt.normalize()
    d["year"] = d["date"].dt.year
    q["year_mismatch_dropped"] = int((d.year != d.FIRE_YEAR).sum())
    d = d[d.year == d.FIRE_YEAR]
    d["doy"] = d["date"].dt.dayofyear
    d["hectares"] = d.FIRE_SIZE * ACRE_HA
    d["large"] = (d.FIRE_SIZE >= LARGE_ACRES).astype(np.int8)
    d["cause"] = d.STAT_CAUSE_DESCR.fillna("Missing/Undefined")
    d["owner"] = d.OWNER_DESCR.fillna("UNKNOWN")
    q["rows_clean"] = int(len(d))
    q["cause_missing_or_undefined"] = int((d.cause == "Missing/Undefined").sum())
    q["discovery_time_missing_share"] = round(float(d.DISCOVERY_TIME.isna().mean()), 3)
    q["large_share"] = round(float(d.large.mean()), 4)
    q["size_ha_quantiles"] = {str(p): float(d.hectares.quantile(p)) for p in (0.5, 0.9, 0.99, 0.999)}
    q["years"] = [int(d.year.min()), int(d.year.max())]
    return d.reset_index(drop=True), q


def split(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"train": d[d.year.between(*TRAIN_YEARS)], "valid": d[d.year.between(*VALID_YEARS)],
            "test": d[d.year.between(*TEST_YEARS)]}
