"""FIRELINE-mode evaluation on the core engine: 120 scenarios, common random numbers, paired statistics, ablations, fleet sensitivity.

Scenario seeds 100-219 are the evaluation set. No setting was tuned on them (the only runs before the evaluation were 4 smoke-test
scenarios with seeds 0-3). Results are appended to a JSONL cache so an interrupted run resumes.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from fireline.core.config import ROOT

OUT = ROOT / "reports" / "evaluation"
EVAL_SEEDS = list(range(100, 220))
FLEETS = {"default": None, "small": {"crew": 2, "engine": 1}, "large": {"crew": 6, "engine": 4, "dozer": 2, "helicopter": 2}}


def make_strategy(key: str):
    from fireline.optim.core_planning import (
        GreedyNearest,
        NoResponse,
        PredictiveContainment,
        ThreatHungarian,
    )
    return {
        "S0": lambda: NoResponse(), "S1": lambda: GreedyNearest(), "S3": lambda: ThreatHungarian(),
        "S4": lambda: PredictiveContainment(name="S4 predictive containment"),
        "S4_nohedge": lambda: PredictiveContainment(hedge=False, name="S4 without wind-shift hedge"),
        "S4_nobreak": lambda: PredictiveContainment(breaks=False, name="S4 without firebreaks"),
        "S4_nolocal": lambda: PredictiveContainment(local_search=False, name="S4 without local search"),
        "S4_m8": lambda: PredictiveContainment(members=8, name="S4 with 8 members"),
        "S3_nobreak": lambda: ThreatHungarian(breaks=False, name="S3 without firebreaks"),
        "S1_nobreak": lambda: GreedyNearest(breaks=False),
    }[key]()


def jobs() -> list[dict]:
    out = [{"group": "main", "fleet": "default", "seed": s, "key": k} for s in EVAL_SEEDS for k in ("S0", "S1", "S3", "S4")]
    out += [{"group": "ablation", "fleet": "default", "seed": s, "key": k} for s in EVAL_SEEDS[:40] for k in ("S4_nohedge", "S4_nobreak", "S4_nolocal", "S4_m8", "S3_nobreak")]
    out += [{"group": "fleet", "fleet": f, "seed": s, "key": k} for f in ("small", "large") for s in EVAL_SEEDS[:40] for k in ("S0", "S1", "S3", "S4")]
    return out


def run_job(job: dict) -> dict:
    from fireline.eval.core_episode import make_scenario, run_episode
    scn = make_scenario(job["seed"], composition=FLEETS[job["fleet"]])
    r = run_episode(scn, make_strategy(job["key"]))
    r.update(group=job["group"], fleet=job["fleet"], key=job["key"], scn_seed=job["seed"], n_shifts=len(scn.shifts),
             wind_speed=float(scn.wind.speed[0]), n_ignitions=len(scn.ignitions))
    return r


def main(workers: int | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "fireline_core_runs.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[(r["group"], r["fleet"], r["scn_seed"], r["key"])] = r
    todo = [j for j in jobs() if (j["group"], j["fleet"], j["seed"], j["key"]) not in done]
    print(f"{len(done)} cached, {len(todo)} to run", flush=True)
    todo.sort(key=lambda j: -(j["key"].startswith("S4")))              # slow jobs first
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 4) - 2)) as ex, cache.open("a") as f:
        for i, r in enumerate(ex.map(run_job, todo, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0:
                print(i, "/", len(todo), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
