"""Turns the evaluation runs into statistics: means with bootstrap CIs, paired differences, Wilcoxon tests (Holm-adjusted), win/tie/loss."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .core_suite import OUT

NAMES = {"S0": "S0 no response", "S1": "S1 greedy nearest", "S3": "S3 threat + Hungarian", "S4": "S4 predictive containment"}
METRICS = ["burned_cells", "value_burned", "peak_active_cells", "containment_step", "actions", "water_used", "travel_m", "idle_fraction",
           "safety_violations", "decision_ms_mean"]


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b; negative means a is better (lower burned area)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 1 else 1.0
    lo, hi = boot_ci(d)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"n": len(d), "mean_diff": float(d.mean()), "ci95": [lo, hi], "median_diff": float(np.median(d)), "p_wilcoxon": p,
            "cohen_dz": float(d.mean() / sd) if sd > 0 else 0.0, "wins": int((d < 0).sum()), "ties": int((d == 0).sum()), "losses": int((d > 0).sum())}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return [float(x) for x in adj]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def wide(df: pd.DataFrame, metric: str, keys: list[str]) -> pd.DataFrame:
    return df.pivot(index="scn_seed", columns="key", values=metric)[keys].dropna()


def summarise(df: pd.DataFrame, keys: list[str]) -> dict:
    out = {}
    for k in keys:
        g = df[df.key == k].sort_values("scn_seed")
        row = {"n": len(g)}
        for m in METRICS:
            x = g[m].to_numpy(float)
            row[m] = {"mean": float(x.mean()), "ci95": list(boot_ci(x)), "median": float(np.median(x))}
        row["containment_rate"] = {"k": int(g.contained.sum()), "n": len(g), "rate": float(g.contained.mean()), "wilson95": wilson(int(g.contained.sum()), len(g))}
        out[k] = row
    return out


def comparisons(df: pd.DataFrame, pairs: list[tuple[str, str]], metrics: list[str]) -> list[dict]:
    rows = []
    for a, b in pairs:
        for m in metrics:
            w = wide(df, m, [a, b])
            r = paired(w[a].to_numpy(), w[b].to_numpy())
            rows.append({"a": a, "b": b, "metric": m, **r})
    for m in metrics:
        idx = [i for i, r in enumerate(rows) if r["metric"] == m]
        adj = holm([rows[i]["p_wilcoxon"] for i in idx])
        for i, p in zip(idx, adj, strict=True):
            rows[i]["p_holm"] = p
    return rows


def main() -> None:
    df = pd.DataFrame([json.loads(x) for x in (OUT / "fireline_core_runs.jsonl").read_text().splitlines()])
    main_df = df[(df.group == "main")]
    keys = ["S0", "S1", "S3", "S4"]
    rep: dict = {"n_scenarios_main": int(main_df.scn_seed.nunique()), "summary": summarise(main_df, keys)}
    pairs = [("S1", "S0"), ("S3", "S0"), ("S4", "S0"), ("S3", "S1"), ("S4", "S1"), ("S4", "S3")]
    rep["paired"] = comparisons(main_df, pairs, ["burned_cells", "value_burned", "peak_active_cells", "safety_violations"])
    # subgroups: where does the predictive planner help or not
    sub = {}
    w = wide(main_df, "burned_cells", keys)
    meta = main_df.drop_duplicates("scn_seed").set_index("scn_seed")[["n_shifts", "wind_speed", "n_ignitions"]].loc[w.index]
    for name, mask in {"no wind shift": meta.n_shifts == 0, "1 shift": meta.n_shifts == 1, "2 shifts": meta.n_shifts == 2,
                       "wind below median": meta.wind_speed < meta.wind_speed.median(), "wind above median": meta.wind_speed >= meta.wind_speed.median(),
                       "1 ignition": meta.n_ignitions == 1, "2 ignitions": meta.n_ignitions == 2}.items():
        ww = w[mask.to_numpy()]
        sub[name] = {"n": len(ww), **{k: float(ww[k].mean()) for k in keys}, "S4_minus_S1": float((ww.S4 - ww.S1).mean()), "S4_minus_S3": float((ww.S4 - ww.S3).mean())}
    rep["subgroups_burned_cells"] = sub
    ab = df[df.group.isin(["ablation"]) | ((df.group == "main") & df.key.isin(["S3", "S4"]) & df.scn_seed.isin(range(100, 140)))]
    ab = ab[ab.scn_seed.isin(range(100, 140))]
    akeys = ["S4", "S4_nohedge", "S4_nobreak", "S4_nolocal", "S4_m8", "S3", "S3_nobreak"]
    rep["ablation_summary"] = summarise(ab, akeys)
    rep["ablation_vs_S4"] = comparisons(ab, [(k, "S4") for k in akeys[1:]], ["burned_cells"])
    fl = {}
    for f in ("small", "default", "large"):
        g = df[(df.fleet == f) & df.scn_seed.isin(range(100, 140)) & ((df.group == "fleet") | ((df.group == "main") & (f == "default")))]
        fl[f] = summarise(g, keys)
        fl[f]["S4_vs_S1"] = paired(*[wide(g, "burned_cells", ["S4", "S1"])[c].to_numpy() for c in ("S4", "S1")])
        fl[f]["S4_vs_S0"] = paired(*[wide(g, "burned_cells", ["S4", "S0"])[c].to_numpy() for c in ("S4", "S0")])
    rep["fleet_sensitivity"] = fl
    (OUT / "fireline_core.json").write_text(json.dumps(rep, indent=1))
    s = rep["summary"]
    print("main n =", rep["n_scenarios_main"])
    for k in keys:
        x = s[k]
        print(f"{NAMES[k]:28s} burned {x['burned_cells']['mean']:.0f} {np.round(x['burned_cells']['ci95'], 0)}  value {x['value_burned']['mean']:.0f}  peak {x['peak_active_cells']['mean']:.0f}  contained {x['containment_rate']['k']}/{x['containment_rate']['n']}  viol {x['safety_violations']['mean']:.2f}  ms {x['decision_ms_mean']['mean']:.0f}")
    for r in rep["paired"]:
        if r["metric"] == "burned_cells":
            print(r["a"], "-", r["b"], f"{r['mean_diff']:.0f} {np.round(r['ci95'], 0)} p_holm={r['p_holm']:.3g} W/T/L {r['wins']}/{r['ties']}/{r['losses']}")


if __name__ == "__main__":
    main()
