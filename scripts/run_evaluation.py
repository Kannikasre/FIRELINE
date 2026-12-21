"""Phase 5 evaluation on SYNTHETIC scenarios. Writes reports/results.{json,csv}, EVALUATION.md, figures.

Design (fixed before any results were seen):
  main set          100 held-out scenarios, seeds 1000-1099, random fleets, 9 strategy variants
  adaptability      20 scenarios x {base, wind shift, wind ramp, moisture drop, gust, fewer units}
  sensitivity       20 scenarios x fleet size / speed / capacity / cooldown / objective weights
Seeds 1-12 were used while developing the strategies (Phase 4) and are not reused here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from fireline.eval.suite import (  # noqa: E402
    REFERENCE_FLEET, STRATEGY_KEYS, holm, paired, random_fleet, run_job, bootstrap_ci,
)

MAIN_SEEDS = list(range(1000, 1100))
ADAPT_SEEDS = list(range(2000, 2020))
SENS_SEEDS = list(range(3000, 3020))
if os.environ.get("FIRELINE_EVAL_SMOKE"):  # wiring check only; never used for reported numbers
    MAIN_SEEDS, ADAPT_SEEDS, SENS_SEEDS = MAIN_SEEDS[:4], ADAPT_SEEDS[:2], SENS_SEEDS[:2]
MAIN_KEYS = list(STRATEGY_KEYS)
KPIS = ["burned_ha", "containment_min", "peak_active_cells", "actions", "water_used", "travel_m",
        "utilisation", "safety_violations", "value_burned", "decision_ms_mean"]
HARD = {"wind": [6.0, 10.0], "rh": [10.0, 20.0], "n_ign": 2}
ADAPT_EVENTS = [None, "wind_shift", "wind_ramp", "moisture_drop", "gust"]
SENS_SETTINGS = {
    "reference (5 units)": ({}, {}, REFERENCE_FLEET),
    "no helicopter (4 units)": ({}, {}, {"crew": 2, "engine": 1, "dozer": 1}),
    "7 units": ({}, {}, {"crew": 3, "engine": 2, "dozer": 1, "helicopter": 1}),
    "9 units": ({}, {}, {"crew": 3, "engine": 2, "dozer": 2, "helicopter": 2}),
    "speed x0.5": ({"speed": 0.5}, {}, REFERENCE_FLEET),
    "speed x2": ({"speed": 2.0}, {}, REFERENCE_FLEET),
    "capacity x0.5": ({"capacity": 0.5}, {}, REFERENCE_FLEET),
    "capacity x2": ({"capacity": 2.0}, {}, REFERENCE_FLEET),
    "cooldown +2 steps": ({"cooldown_add": 2}, {}, REFERENCE_FLEET),
}
WEIGHT_SETTINGS = {
    "weights: water x10": {"water": 0.5},
    "weights: travel x10": {"travel": 0.2},
    "weights: active_cell x0.3": {"active_cell": 0.9},
    "weights: active_cell x3": {"active_cell": 9.0},
}


def scn(seed: int, comp: dict, extra: dict | None = None, event: str | None = None) -> dict:
    base = {"seed": seed, "composition": comp, "wind": [4.0, 12.0], "rh": [10.0, 30.0],
            "n_ign": 1 + seed % 3}
    base.update(extra or {})
    base["event"] = event
    return base


def build_jobs() -> list[dict]:
    jobs: list[dict] = []
    for sd in MAIN_SEEDS:
        for k in MAIN_KEYS:
            jobs.append({"group": "main", "strategy": k, "scn": scn(sd, random_fleet(sd))})
    for sd in ADAPT_SEEDS:
        for ev in ADAPT_EVENTS:
            for k in ("S0", "S1", "S3p", "S4p"):
                jobs.append({"group": "adapt", "setting": ev or "base", "strategy": k,
                             "scn": scn(sd, REFERENCE_FLEET, HARD, ev)})
        for k in ("S0", "S1", "S3p", "S4p"):
            jobs.append({"group": "adapt", "setting": "fewer_units", "strategy": k,
                         "scn": scn(sd, {"crew": 2, "engine": 1}, HARD)})
    for sd in SENS_SEEDS:
        for name, (sc, _, comp) in SENS_SETTINGS.items():
            for k in ("S1", "S3p", "S4p"):
                jobs.append({"group": "sens", "setting": name, "strategy": k, "scale": sc,
                             "scn": scn(sd, comp, HARD)})
        for name, w in WEIGHT_SETTINGS.items():
            jobs.append({"group": "sens", "setting": name, "strategy": "S4p", "weights": w,
                         "scn": scn(sd, REFERENCE_FLEET, HARD)})
    return jobs


def arr(rows: list[dict], key: str, k: str, kpi: str) -> np.ndarray:
    sel = sorted((r for r in rows if r["key"] == k), key=lambda r: r["scn_seed"])
    return np.array([float(r[kpi]) for r in sel])


def summarise(rows: list[dict], keys: list[str]) -> dict:
    s0 = arr(rows, "", "S0", "value_burned") if any(r["key"] == "S0" for r in rows) else None
    out = {}
    for k in keys:
        e: dict = {"n": int(len(arr(rows, "", k, "burned_ha")))}
        for kpi in KPIS:
            x = arr(rows, "", k, kpi)
            lo, hi = bootstrap_ci(x)
            e[kpi] = {"mean": float(x.mean()), "ci_lo": lo, "ci_hi": hi, "median": float(np.median(x)),
                      "worst": float(x.max())}
        e["contained_rate"] = float(arr(rows, "", k, "contained").mean())
        e["travel_per_unit_m"] = float(np.mean([np.mean(r["travel_per_unit_m"]) if r["travel_per_unit_m"] else 0.0
                                                 for r in sorted((r for r in rows if r["key"] == k),
                                                                 key=lambda r: r["scn_seed"])]))
        e["idle_fraction"] = 1.0 - e["utilisation"]["mean"] if k != "S0" else None
        if s0 is not None:
            prot = s0 - arr(rows, "", k, "value_burned")
            e["value_protected"] = {"mean": float(prot.mean()), "ci": list(bootstrap_ci(prot))}
        out[k] = e
    return out


def comparisons(rows: list[dict]) -> list[dict]:
    pairs = [("S1", k) for k in MAIN_KEYS if k != "S1"] + [
        ("S3p", "S4p"), ("S3", "S3p"), ("S4", "S4p"), ("S4p_nb", "S4p"), ("S3p_nb", "S3p")]
    out = []
    for base, new in pairs:
        for kpi in ("burned_ha", "containment_min", "water_used", "travel_m"):
            p = paired(arr(rows, "", new, kpi), arr(rows, "", base, kpi))
            out.append({"new": new, "base": base, "kpi": kpi, **p})
    heads = [c for c in out if c["kpi"] == "burned_ha" and c["base"] == "S1"]
    adj = holm([c["p_wilcoxon"] for c in heads])
    for c, a in zip(heads, adj):
        c["p_holm"] = a
    return out


def group_means(rows: list[dict], setting_key: str = "setting") -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r[setting_key], {}).setdefault(r["key"], []).append(r)
    res = {}
    for setting, by in out.items():
        res[setting] = {}
        for k, rs in by.items():
            rs = sorted(rs, key=lambda r: r["scn_seed"])
            res[setting][k] = {"burned_ha": float(np.mean([r["burned_ha"] for r in rs])),
                               "containment_min": float(np.mean([r["containment_min"] for r in rs])),
                               "contained_rate": float(np.mean([r["contained"] for r in rs])),
                               "water_used": float(np.mean([r["water_used"] for r in rs])),
                               "travel_m": float(np.mean([r["travel_m"] for r in rs]))}
    return res


def lineage(elapsed: float) -> dict:
    h = hashlib.sha256()
    for p in sorted((ROOT / "config").glob("*.yaml")):
        h.update(p.read_bytes())
    return {"git_commit": "none (not a git repository)", "config_sha256": h.hexdigest(),
            "data_manifest_sha256": hashlib.sha256((ROOT / "data" / "MANIFEST.json").read_bytes()).hexdigest()
            if (ROOT / "data" / "MANIFEST.json").exists() else None,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "cpus": os.cpu_count(), "elapsed_s": round(elapsed, 1),
            "main_seeds": [MAIN_SEEDS[0], MAIN_SEEDS[-1]], "adapt_seeds": [ADAPT_SEEDS[0], ADAPT_SEEDS[-1]],
            "sens_seeds": [SENS_SEEDS[0], SENS_SEEDS[-1]], "data": "SYNTHETIC terrain and scenarios"}


def main() -> None:
    t0 = time.time()
    jobs = build_jobs()
    order = sorted(range(len(jobs)), key=lambda i: -("S4" in jobs[i]["strategy"]))
    print(f"{len(jobs)} episodes", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as ex:
        res = list(ex.map(run_job, [jobs[i] for i in order], chunksize=2))
    results = [None] * len(jobs)
    for i, r in zip(order, res):
        results[i] = r
    rows = [r for r in results if r is not None]
    main_rows = [r for r in rows if r["group"] == "main"]
    adapt_rows = [r for r in rows if r["group"] == "adapt"]
    sens_rows = [r for r in rows if r["group"] == "sens"]

    out = {
        "label": "SYNTHETIC terrain and scenarios. Fuel and unit parameters are uncalibrated assumptions.",
        "lineage": lineage(time.time() - t0),
        "strategies": STRATEGY_KEYS,
        "main": {"n_scenarios": len(MAIN_SEEDS), "summary": summarise(main_rows, MAIN_KEYS),
                 "comparisons": comparisons(main_rows)},
        "adaptability": group_means(adapt_rows),
        "sensitivity": group_means(sens_rows),
    }
    # honest reporting: scenarios where the main method is not better
    seeds = sorted({r["scn_seed"] for r in main_rows})
    b = {k: dict(zip(seeds, arr(main_rows, "", k, "burned_ha"))) for k in MAIN_KEYS}
    out["main"]["not_better"] = {
        f"S4p_vs_{o}": [{"seed": s, "S4p_ha": b["S4p"][s], f"{o}_ha": b[o][s]}
                        for s in seeds if b["S4p"][s] > b[o][s]]
        for o in ("S1", "S3p")}
    reports = ROOT / ("reports_smoke" if os.environ.get("FIRELINE_EVAL_SMOKE") else "reports")
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    drop = {"travel_per_unit_m"}
    (reports / "results.json").write_text(json.dumps(out, indent=1))
    with (reports / "results.csv").open("w", newline="") as f:
        cols = ["group", "setting", "key", "scenario", "scn_seed", "event", "n_units", "burned_ha", "contained",
                "containment_min", "peak_active_cells", "actions", "water_used", "travel_m", "utilisation",
                "safety_violations", "value_burned", "decision_ms_mean", "decision_ms_max"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if k not in drop})
    json.dump(rows, (reports / "episodes_raw.json").open("w"))
    print("done in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
