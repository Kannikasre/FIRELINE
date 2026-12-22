"""Auto-detect a file's role, map columns to canonical fields, and guess units. Suggestions only; user confirms."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .schema import FIELDS, ROLES


@dataclass
class Suggestion:
    column: str
    field: str | None
    confidence: float
    reason: str
    unit: str | None = None
    unit_reason: str | None = None


def _is_text(s: pd.Series) -> bool:
    """True for object and pandas string dtypes (pandas 3 reads text as 'str', not object)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_")


def _numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _value_fit(name: str, s: pd.Series) -> float:
    """0..1 plausibility of the values for a canonical field (used to break ties and gate weak name matches)."""
    f = FIELDS[name]
    if f.kind == "cat":
        v = s.dropna().astype(str).str.lower()
        return 1.0 if 0 < v.nunique() <= 30 else 0.2
    if f.kind in ("id", "time"):
        return 0.8
    n = _numeric(s).dropna()
    if n.empty:
        return 0.0
    n = n[~n.isin([-999, -9999])]
    if n.empty:
        return 0.3
    lo, hi = np.nanpercentile(n, [2, 98])
    flo = f.lo if f.lo is not None else -np.inf
    fhi = f.hi if f.hi is not None else np.inf
    # allow a unit change (ft, km/h) by tolerating 4x on the upper bound
    inside = ((lo >= flo - 1e-9) and (hi <= fhi * 4 if np.isfinite(fhi) else True))
    return 1.0 if inside else 0.35


def suggest_columns(df: pd.DataFrame) -> list[Suggestion]:
    out: list[Suggestion] = []
    taken: set[str] = set()
    cand: list[tuple[float, str, str, str]] = []
    for col in df.columns:
        n = _norm(col)
        if re.search(r"(^|_)unit$", n):   # a column that only says which unit another column uses
            continue
        for fname, f in FIELDS.items():
            if n == fname:
                cand.append((0.98, col, fname, "exact name match"))
                continue
            for syn in f.synonyms:
                if re.search(syn, n):
                    cand.append((0.75, col, fname, f"name resembles '{fname}'"))
                    break
    cand.sort(key=lambda t: -t[0])
    chosen: dict[str, tuple[float, str, str]] = {}
    for conf, col, fname, why in cand:
        if col in chosen or fname in taken:
            continue
        fit = _value_fit(fname, df[col])
        conf2 = conf * (0.6 + 0.4 * fit)
        if fit < 0.3 and conf < 0.9:
            continue
        chosen[col] = (conf2, fname, why + ("" if fit >= 0.9 else "; values look unusual for this field"))
        taken.add(fname)
    for col in df.columns:
        unit, ureason = guess_unit(col, df, chosen.get(col, (0, None, ""))[1], df.columns)
        if col in chosen:
            c, fname, why = chosen[col]
            out.append(Suggestion(col, fname, round(float(c), 2), why, unit, ureason))
        else:
            out.append(Suggestion(col, None, 0.0, "no confident match", unit, ureason))
    return out


def guess_unit(col: str, df: pd.DataFrame, fname: str | None, columns: pd.Index) -> tuple[str | None, str | None]:
    n = _norm(col)
    s = df[col]
    if fname == "wind_speed":
        for pat, u in ((r"km_?h|kph", "km/h"), (r"mph", "mph"), (r"(^|_)kn(ots?)?($|_)", "kn"), (r"m_?s", "m/s")):
            if re.search(pat, n):
                return u, f"unit in column name ('{col}')"
        uc = _unit_column(df, "speed_unit", "wind_speed_unit", "unit")
        if uc:
            return "per-row", f"column '{uc}' holds the unit per row"
        v = _numeric(s).dropna()
        if len(v) and v.quantile(0.98) > 25:
            return "km/h", f"98th percentile {v.quantile(0.98):.0f} exceeds typical m/s winds; km/h likely (confirm)"
        return "m/s", "assumed default (confirm)"
    if fname == "elevation":
        uc = _unit_column(df, "elevation_unit", "elev_unit", "unit")
        if uc:
            return "per-row", f"column '{uc}' holds the unit per row"
        if re.search(r"(^|_)ft|feet", n):
            return "ft", f"unit in column name ('{col}')"
        return "m", "assumed default (confirm)"
    if fname == "thermal_value":
        uc = _unit_column(df, "thermal_unit", "unit")
        if uc:
            return "per-row", f"column '{uc}' holds the unit per row"
        v = _numeric(s).dropna()
        v = v[v > -900]
        if len(v) and v.quantile(0.9) > 1.5:
            return "pct", "most values exceed 1; percent likely (confirm)"
        return "fraction", "values within 0..1 (confirm)"
    if fname == "temp_c":
        if re.search(r"(^|_)k($|_)|kelvin", n):
            return "K", "name indicates Kelvin"
        if re.search(r"(^|_)f($|_)|fahrenheit", n):
            return "F", "name indicates Fahrenheit"
        v = _numeric(s).dropna()
        if len(v) and v.median() > 200:
            return "K", "median above 200; Kelvin likely"
        return "C", "assumed default (confirm)"
    return None, None


def _unit_column(df: pd.DataFrame, *names: str) -> str | None:
    for c in df.columns:
        if _norm(c) in names and _is_text(df[c]) and df[c].nunique() <= 6:
            return c
    return None


def detect_role(df: pd.DataFrame, suggestions: list[Suggestion]) -> dict:
    mapped = {s.field for s in suggestions if s.field}
    scores = {}
    for role, spec in ROLES.items():
        req, opt = spec["req"], spec["opt"]
        r = sum(f in mapped for f in req) / len(req)
        o = sum(f in mapped for f in opt) / max(len(opt), 1)
        scores[role] = round(0.8 * r + 0.2 * o, 3)
    best = max(scores, key=lambda k: scores[k])
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    conf = scores[best]
    if conf < 0.4:
        return {"role": None, "confidence": conf, "scores": scores,
                "message": "Could not tell what kind of data this is. Choose a role and map the columns by hand."}
    margin = ranked[0][1] - ranked[1][1]
    return {"role": best, "confidence": round(min(1.0, conf * (0.7 + min(margin, 0.3))), 2), "scores": scores,
            "message": f"Looks like {best} data ({int(conf * 100)}% of the expected columns found)."}


def analyse(df: pd.DataFrame) -> dict:
    sug = suggest_columns(df)
    return {"role": detect_role(df, sug), "suggestions": [asdict(s) for s in sug]}
