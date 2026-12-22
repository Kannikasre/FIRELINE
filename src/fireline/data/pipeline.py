"""Ordered, non-destructive cleaning pipeline. Deterministic and idempotent: running it on its own output changes nothing.

Every step appends log entries {step, field, action, n, detail}. The raw frame is never modified.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

from .schema import FIELDS, SENTINEL_STR, SENTINELS_NUM, Mapping

GRID = 64
LAND_COVER_CODES = {"rock": 0, "grass": 1, "shrub": 2, "forest": 3}

_SPEED = {"m/s": 1.0, "ms": 1.0, "mps": 1.0, "km/h": 1 / 3.6, "kmh": 1 / 3.6, "kph": 1 / 3.6,
          "mph": 0.44704, "kn": 0.514444, "kt": 0.514444, "knots": 0.514444}
_LEN = {"m": 1.0, "meter": 1.0, "metre": 1.0, "ft": 0.3048, "feet": 0.3048, "foot": 0.3048}
_FRAC = {"fraction": 1.0, "frac": 1.0, "ratio": 1.0, "pct": 0.01, "%": 0.01, "percent": 0.01}


@dataclass
class StepConfig:
    name: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Result:
    df: pd.DataFrame
    log: list[dict]
    layers: dict[str, list]
    steps: list[dict]


class Ctx:
    def __init__(self, df: pd.DataFrame, mapping: Mapping) -> None:
        self.df, self.mapping, self.log = df, mapping, []
        self.layers: dict[str, list] = {}
        self.cols = set(df.columns)

    def has(self, *names: str) -> bool:
        return all(n in self.df.columns for n in names)

    def note(self, step: str, field_: str, action: str, n: int, detail: str = "") -> None:
        self.log.append({"step": step, "field": field_, "action": action, "n": int(n), "detail": detail})

    def touch(self, mask: pd.Series) -> None:
        self.df.loc[mask, "_touch"] = self.df.loc[mask, "_touch"] + 1

    def numeric_fields(self) -> list[str]:
        return [c for c in self.df.columns if c in FIELDS and FIELDS[c].kind == "num"]

    def rc(self) -> tuple[pd.Series, pd.Series] | None:
        return cell_rc(self.df)


def cell_rc(d: pd.DataFrame) -> tuple[pd.Series, pd.Series] | None:
    """(row, col) on the 64x64 grid from cell_id (Cxxxx = row*64+col) or x_m/y_m (100 m cells); NaN when invalid."""
    if "cell_id" in d:
        n = d["cell_id"].astype("string").str.extract(r"^[Cc]?(\d+)$")[0].astype(float)
        ok = n.between(0, GRID * GRID - 1)
        return (n // GRID).where(ok), (n % GRID).where(ok)
    if "x_m" in d and "y_m" in d:
        x, y = (pd.to_numeric(d[k], errors="coerce") // 100 for k in ("x_m", "y_m"))
        ok = x.between(0, GRID - 1) & y.between(0, GRID - 1)
        return y.where(ok), x.where(ok)
    return None


def interp_short_gaps(s: pd.Series, limit: int) -> pd.Series:
    """Linear interpolation, but only inside gaps whose TOTAL length is <= limit (no partial fill of long gaps)."""
    full = s.interpolate(limit_area="inside")
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    return s.where(~(isna & (run_len <= limit)), full)


def group_keys(d: pd.DataFrame, key: str) -> list[str]:
    """Sensor key, prefixed by scenario_id when present so series never mix scenarios."""
    return (["scenario_id"] if "scenario_id" in d else []) + [key]


Step = Callable[..., None]
STEPS: dict[str, tuple[Step, str]] = {}


def step(name: str, doc: str) -> Callable[[Step], Step]:
    def deco(fn: Step) -> Step:
        STEPS[name] = (fn, doc)
        return fn
    return deco


@step("invalidate_sentinels", "Turn sentinel codes (-999, 9999, 'N/A', ...) into missing values.")
def s_sentinels(ctx: Ctx, values: list[float] | None = None, strings: bool = True) -> None:
    vals = list(values) if values is not None else list(SENTINELS_NUM)
    for c in list(ctx.df.columns):
        if c.startswith("_"):
            continue
        s = ctx.df[c]
        if c in FIELDS and FIELDS[c].kind == "num":
            if s.dtype == object or str(s.dtype).startswith("str"):
                low = s.astype("string").str.strip().str.lower()
                m = low.isin(SENTINEL_STR) if strings else pd.Series(False, index=s.index)
                n_str = int(m.sum())
                ctx.df[c] = pd.to_numeric(s, errors="coerce")
                bad = ctx.df[c].isna() & ~s.isna()
                if n_str or bad.sum():
                    ctx.note("invalidate_sentinels", c, "text_to_missing", int(bad.sum()), "non-numeric text became missing")
                s = ctx.df[c]
            m2 = s.isin(vals)
            if m2.any():
                ctx.touch(m2)
                ctx.df.loc[m2, c] = np.nan
                ctx.note("invalidate_sentinels", c, "sentinel_to_missing", m2.sum(), f"values {sorted(set(s[m2]))}")
        elif c in FIELDS and FIELDS[c].kind == "cat":
            low = s.astype("string").str.strip().str.lower()
            m = low.isin(SENTINEL_STR) & s.notna()
            if m.any():
                ctx.df.loc[m, c] = np.nan
                ctx.note("invalidate_sentinels", c, "text_to_missing", m.sum())
            ctx.df[c] = ctx.df[c].astype("string").str.strip().str.lower()


@step("deduplicate", "Drop exact duplicate rows, then rows repeating the same key (first kept).")
def s_dedupe(ctx: Ctx, key: str | None = None) -> None:
    d = ctx.df
    data_cols = [c for c in d.columns if not c.startswith("_")]
    m = d.duplicated(subset=data_cols)
    if m.any():
        ctx.note("deduplicate", "*", "exact_duplicate_rows_removed", m.sum())
        d = d[~m]
    key = key or next((k for k in ("packet_id",) if k in d.columns), None)
    if key and key in d.columns:
        m = d.duplicated(subset=[key])
        if m.any():
            ctx.note("deduplicate", key, "repeated_key_removed", m.sum(), "rows differ but share the key; first kept")
            d = d[~m]
    ctx.df = d.reset_index(drop=True)


def _unit_factor(table: dict[str, float], u: str) -> float | None:
    return table.get(str(u).strip().lower())


@step("normalise_units", "Convert km/h or mph to m/s, ft to m, percent to fraction, K or F to C.")
def s_units(ctx: Ctx) -> None:
    d, mp = ctx.df, ctx.mapping
    rules = [("wind_speed", _SPEED, "m/s"), ("elevation", _LEN, "m"), ("thermal_value", _FRAC, "fraction")]
    for f, table, canon in rules:
        if f not in d:
            continue
        uc = mp.unit_columns.get(f)
        if uc and uc in d:
            units = d[uc].astype("string").str.strip().str.lower()
            fac = units.map(lambda u, t=table: _unit_factor(t, u) if isinstance(u, str) else np.nan).astype(float)
            unknown = units.notna() & fac.isna()
            if unknown.any():
                ctx.note("normalise_units", f, "unknown_unit_invalidated", unknown.sum(), f"units {sorted(set(units[unknown]))}")
                ctx.df.loc[unknown, f] = np.nan
            d = ctx.df
            conv = fac.notna() & (fac != 1.0)
            ctx.df[f] = d[f] * fac.where(fac.notna(), 1.0)
            ctx.touch(conv)
            ctx.df[uc] = canon
            by = {u: int(n) for u, n in units[conv].value_counts().items()}
            if by:
                ctx.note("normalise_units", f, "converted_to_" + canon.replace("/", "_per_"), conv.sum(), f"from {by}")
        else:
            u = mp.units.get(f, canon)
            fac1 = _unit_factor(table, u)
            if fac1 is None:
                ctx.note("normalise_units", f, "unknown_unit_left_unchanged", 0, f"declared unit {u!r}")
            elif fac1 != 1.0:
                ctx.df[f] = ctx.df[f] * fac1
                ctx.note("normalise_units", f, "converted_to_" + canon.replace("/", "_per_"), ctx.df[f].notna().sum(), f"from {u}")
        d = ctx.df
    if "temp_c" in d:
        u = mp.units.get("temp_c", "C")
        if u == "K":
            ctx.df["temp_c"] = d["temp_c"] - 273.15
            ctx.note("normalise_units", "temp_c", "converted_to_C", d["temp_c"].notna().sum(), "from K")
        elif u == "F":
            ctx.df["temp_c"] = (d["temp_c"] - 32) * 5 / 9
            ctx.note("normalise_units", "temp_c", "converted_to_C", d["temp_c"].notna().sum(), "from F")


@step("fix_angles", "Wind direction must be 0-360 degrees: invalidate (default) or wrap impossible values; optionally flip from/toward.")
def s_angles(ctx: Ctx, mode: str = "invalidate", convention: str = "from") -> None:
    c = "wind_from_deg"
    if c not in ctx.df:
        return
    s = pd.to_numeric(ctx.df[c], errors="coerce")
    bad = (s < 0) | (s > 360)
    if bad.any():
        ctx.touch(bad)
        if mode == "wrap":
            s = s.where(~bad, s % 360)
            ctx.note("fix_angles", c, "wrapped_into_0_360", bad.sum())
        else:
            s = s.where(~bad, np.nan)
            ctx.note("fix_angles", c, "impossible_to_missing", bad.sum(), "outside 0..360")
    s = s.where(s != 360, 0.0)
    if convention == "toward":  # file stores the direction the wind blows toward -> store 'from'
        s = (s + 180) % 360
        ctx.note("fix_angles", c, "flipped_toward_to_from", s.notna().sum())
    ctx.df[c] = s


@step("range_check", "Invalidate values outside the physically valid range of each field (e.g. humidity above 100).")
def s_range(ctx: Ctx, skip: list[str] | None = None) -> None:
    for c in ctx.numeric_fields():
        if skip and c in skip:
            continue
        f = FIELDS[c]
        s = pd.to_numeric(ctx.df[c], errors="coerce")
        bad = pd.Series(False, index=s.index)
        if f.lo is not None:
            bad |= s < f.lo
        if f.hi is not None:
            bad |= s > f.hi
        if c in ("wind_from_deg",):
            continue
        if bad.any():
            ctx.touch(bad)
            ctx.df.loc[bad, c] = np.nan
            ctx.note("range_check", c, "out_of_range_to_missing", bad.sum(), f"valid {f.lo}..{f.hi} {f.unit or ''}".strip())


@step("spike_filter", "Hampel filter: per sensor, drop readings far from the rolling median (optional).")
def s_spike(ctx: Ctx, fields: list[str] | None = None, window: int = 7, k: float = 5.0) -> None:
    key = "station_id" if "station_id" in ctx.df else ("cell_id" if "cell_id" in ctx.df else None)
    tcol = next((t for t in ("event_step", "hour", "timestamp") if t in ctx.df), None)
    if not key or not tcol:
        ctx.note("spike_filter", "*", "skipped", 0, "needs a sensor id and a time column")
        return
    d = ctx.df.sort_values(group_keys(ctx.df, key) + [tcol])
    gk = group_keys(d, key)
    for c in fields or [f for f in ("wind_speed", "temp_c", "humidity_pct") if f in d]:
        g = d.groupby(gk)[c]
        med = g.transform(lambda s: s.rolling(window, center=True, min_periods=3).median())
        mad = (d[c] - med).abs().groupby([d[k] for k in gk]).transform(lambda s: s.rolling(window, center=True, min_periods=3).median())
        bad = (d[c] - med).abs() > k * 1.4826 * mad.clip(lower=1e-6)
        bad &= med.notna() & d[c].notna()
        if bad.any():
            d.loc[bad, c] = np.nan
            ctx.note("spike_filter", c, "spike_to_missing", bad.sum(), f"|x-median|>{k} robust sigma, window {window}")
    ctx.df = d.sort_index()


@step("impute", "Fill missing values with a limited, flagged method (spatial, temporal or median). Large gaps stay missing.")
def s_impute(ctx: Ctx, method: str = "auto", gap_limit: int = 2, min_neighbours: int = 3, fallback: str = "class_median",
             fields: list[str] | None = None) -> None:
    d = ctx.df
    targets = fields or [c for c in ctx.numeric_fields() if d[c].isna().any() and c not in ("x_m", "y_m", "event_step", "available_step", "ignited_next_step")]
    rc = ctx.rc()
    spatial_ok = rc is not None and ("land_cover" in d or "elevation" in d) and ("event_step" not in d and "hour" not in d)
    for c in targets:
        miss = d[c].isna()
        if not miss.any():
            continue
        m = method if method != "auto" else ("spatial" if spatial_ok else ("temporal" if any(t in d for t in ("event_step", "hour")) else "median"))
        flag = f"{c}__imputed"
        d[flag] = d.get(flag, 0)
        n0 = int(miss.sum())
        if m == "spatial" and rc is not None:
            r, col = rc
            ok = r.notna() & col.notna()
            g = np.full((GRID, GRID), np.nan)
            g[r[ok & ~miss].astype(int), col[ok & ~miss].astype(int)] = d.loc[ok & ~miss, c].to_numpy()
            filled = np.zeros_like(g, dtype=bool)
            for _ in range(gap_limit):
                valid = ~np.isnan(g)
                num = ndimage.convolve(np.where(valid, g, 0.0), np.ones((3, 3)), mode="constant")
                cnt = ndimage.convolve(valid.astype(float), np.ones((3, 3)), mode="constant")
                new = (~valid) & (cnt >= min_neighbours)
                if not new.any():
                    break
                g[new] = num[new] / cnt[new]
                filled |= new
            idx = d.index[miss & ok]
            vals = g[r[idx].astype(int), col[idx].astype(int)]
            use = ~np.isnan(vals)
            d.loc[idx[use], c] = vals[use]
            d.loc[idx[use], flag] = 1
            d.loc[idx[use], "_touch"] += 1
            ctx.note("impute", c, "spatial_neighbour_mean", int(use.sum()), f"3x3 mean, >= {min_neighbours} neighbours, up to {gap_limit} passes")
        elif m == "temporal":
            key = next((k for k in ("station_id", "cell_id") if k in d), None)
            t = next((t for t in ("event_step", "hour") if t in d), None)
            if key and t:
                d = d.sort_values(group_keys(d, key) + [t])
                gk = group_keys(d, key)
                before = d[c].isna()
                if c == "wind_from_deg":  # circular: interpolate the unit vector, not the angle
                    rad = np.deg2rad(d[c])
                    sn = d.assign(_s=np.sin(rad)).groupby(gk)["_s"].transform(lambda x: interp_short_gaps(x, gap_limit))
                    cs = d.assign(_c=np.cos(rad)).groupby(gk)["_c"].transform(lambda x: interp_short_gaps(x, gap_limit))
                    ang = (np.rad2deg(np.arctan2(sn, cs)) % 360).round(3)
                    d[c] = d[c].where(d[c].notna(), ang)
                else:
                    d[c] = d.groupby(gk)[c].transform(lambda s: interp_short_gaps(s, gap_limit))
                m2 = before & d[c].notna()
                d.loc[m2, flag] = 1
                d.loc[m2, "_touch"] += 1
                ctx.note("impute", c, "temporal_linear", int(m2.sum()), f"per {key}{' per scenario' if 'scenario_id' in d else ''}, gaps of up to {gap_limit} samples, interior only")
                d = d.sort_index()
        remaining = d[c].isna()
        if m == "median" or (fallback != "none" and remaining.any() and m != "none"):
            grp = "land_cover" if (fallback == "class_median" and "land_cover" in d) else None
            if grp:
                fill = d.groupby(grp)[c].transform("median")
            else:
                fill = pd.Series(d[c].median(), index=d.index)
            m3 = remaining & fill.notna()
            d.loc[m3, c] = fill[m3]
            d.loc[m3, flag] = 2
            d.loc[m3, "_touch"] += 1
            ctx.note("impute", c, "median_fallback" if m != "median" else "median", int(m3.sum()),
                     f"by {grp or 'all rows'}; flag value 2 (larger gap, lower trust)")
        left = int(d[c].isna().sum())
        if left:
            ctx.note("impute", c, "left_missing", left, "gap larger than limit")
        if n0 == 0:
            d = d.drop(columns=[flag])
    ctx.df = d


@step("aggregate_time", "Average readings per sensor over time windows of N steps (weather and thermal packets).")
def s_aggregate(ctx: Ctx, window_steps: int = 3) -> None:
    d = ctx.df
    t = "event_step" if "event_step" in d else None
    key = "station_id" if "station_id" in d else ("cell_id" if "cell_id" in d else None)
    if not t or not key or window_steps <= 1:
        ctx.note("aggregate_time", "*", "skipped", 0, "needs sensor id and event_step, window > 1")
        return
    d = d.assign(_win=(d[t] // window_steps) * window_steps)
    num = [c for c in d.select_dtypes("number").columns if c not in (t, "_win", "_touch") and not c.endswith("__imputed")]
    extra = [c for c in ("x_m", "y_m", "scenario_id") if c in d and c not in num and c != key]
    agg = d.groupby(group_keys(d, key) + ["_win"] + [e for e in extra if e not in (key, "scenario_id")], dropna=False)[num].mean(numeric_only=True).reset_index()
    agg = agg.rename(columns={"_win": t})
    ctx.note("aggregate_time", "*", "rows_aggregated", len(d) - len(agg), f"{len(d)} -> {len(agg)} rows, window {window_steps} steps")
    agg["_touch"] = 0
    ctx.df = agg


@step("resample_grid", "Place values on the shared 64x64 grid (100 m): mean per cell for numbers, mode for categories, IDW for sparse stations.")
def s_grid(ctx: Ctx, idw_power: float = 2.0, scenario: str | None = None) -> None:
    d = ctx.df
    if "scenario_id" in d:
        if scenario is None and d["scenario_id"].nunique() > 1:
            ctx.note("resample_grid", "*", "skipped", 0, f"{d['scenario_id'].nunique()} scenarios in one table; choose one with the 'scenario' parameter")
            return
        if scenario is not None:
            d = ctx.df = ctx.df[ctx.df["scenario_id"].astype(str) == str(scenario)].copy()
            ctx.note("resample_grid", "scenario_id", "filtered_to_scenario", len(d), str(scenario))
    rc = ctx.rc()
    if rc is None:
        ctx.note("resample_grid", "*", "skipped", 0, "no cell_id or x_m/y_m columns")
        return
    r, c = rc
    ok = r.notna() & c.notna()
    sparse = ok.sum() > 0 and d.loc[ok].groupby([r[ok], c[ok]]).ngroups < 0.25 * GRID * GRID
    for f in ctx.numeric_fields() + [x for x in d.columns if x.endswith("__imputed")] + ["_touch"]:
        if f in ("x_m", "y_m"):
            continue
        s = pd.to_numeric(d[f], errors="coerce")
        good = ok & s.notna()
        if not good.any():
            continue
        if f == "_touch" or f.endswith("__imputed"):
            g = np.zeros((GRID, GRID))
            np.add.at(g, (r[good].astype(int), c[good].astype(int)), (s[good] > 0).astype(float))
        else:
            grp = s[good].groupby([r[good].astype(int), c[good].astype(int)]).mean()
            g = np.full((GRID, GRID), np.nan)
            g[grp.index.get_level_values(0), grp.index.get_level_values(1)] = grp.to_numpy()
            if sparse:
                pts = np.array([[a, b] for a, b in grp.index])
                vals = grp.to_numpy()
                rr, cc = np.indices((GRID, GRID))
                dist2 = (rr[..., None] - pts[:, 0]) ** 2 + (cc[..., None] - pts[:, 1]) ** 2 + 1e-9
                w = dist2 ** (-idw_power / 2)
                g = (w * vals).sum(-1) / w.sum(-1)
        ctx.layers[f] = _to_list(g)
    if "land_cover" in d:
        lc = d["land_cover"].map(LAND_COVER_CODES)
        good = ok & lc.notna()
        g = np.full((GRID, GRID), np.nan)
        for (rr, cc), grp in lc[good].groupby([r[good].astype(int), c[good].astype(int)]):
            g[rr, cc] = grp.mode().iloc[0]
        ctx.layers["land_cover_code"] = _to_list(g)
    ctx.note("resample_grid", "*", "layers_built", len(ctx.layers),
             (f"IDW p={idw_power:g} (sparse stations)" if sparse else "mean per 100 m cell") + f"; {int(ok.sum())} rows placed, {int((~ok).sum())} without a valid cell")


def _to_list(g: np.ndarray) -> list:
    return [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in g]


def _default(role: str) -> list[StepConfig]:
    imp = {"terrain": StepConfig("impute", True, {"gap_limit": 2, "fallback": "class_median"}),
           "weather": StepConfig("impute", True, {"gap_limit": 2, "fallback": "none"}),
           # Never invent sensor evidence: missing thermal readings stay missing unless the user opts in.
           "thermal": StepConfig("impute", False, {"gap_limit": 2, "fallback": "none"})}.get(
        role, StepConfig("impute", True, {"method": "median", "fallback": "none"}))
    return [StepConfig("invalidate_sentinels"), StepConfig("deduplicate"), StepConfig("normalise_units"),
            StepConfig("fix_angles"), StepConfig("range_check"), StepConfig("spike_filter", False),
            imp, StepConfig("aggregate_time", False, {"window_steps": 3}),
            StepConfig("resample_grid", role == "terrain")]


DEFAULT_STEPS: dict[str, list[StepConfig]] = {
    r: _default(r) for r in ("terrain", "weather", "thermal", "transitions", "resources", "truth")}


def apply_mapping(df: pd.DataFrame, mapping: Mapping) -> pd.DataFrame:
    """Rename mapped columns to canonical names; unmapped columns are kept untouched. Unit columns stay as-is."""
    ren = {k: v for k, v in mapping.columns.items() if k in df.columns}
    out = df.rename(columns=ren).copy()
    for f, col in list(mapping.unit_columns.items()):
        mapping.unit_columns[f] = ren.get(col, col)
    out["_touch"] = 0
    return out


def run_pipeline(raw: pd.DataFrame, mapping: Mapping, steps: list[StepConfig],
                 progress: Callable[[int, int, str], None] | None = None) -> Result:
    ctx = Ctx(apply_mapping(raw, mapping), mapping)
    active = [s for s in steps if s.enabled]
    report = []
    for i, s in enumerate(active):
        if s.name not in STEPS:
            raise ValueError(f"unknown step '{s.name}'")
        if progress:
            progress(i, len(active), s.name)
        n_log, t0, rows0 = len(ctx.log), time.perf_counter(), len(ctx.df)
        STEPS[s.name][0](ctx, **s.params)
        report.append({"step": s.name, "rows_before": rows0, "rows_after": len(ctx.df), "events": len(ctx.log) - n_log,
                       "seconds": round(time.perf_counter() - t0, 4)})
    if progress:
        progress(len(active), len(active), "done")
    return Result(ctx.df, ctx.log, ctx.layers, report)
