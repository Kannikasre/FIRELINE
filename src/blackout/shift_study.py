"""Wind-shift study: how fast the online wind estimate recovers after a shift, and what a shift costs the forecast.

There is no ground-truth wind in the dataset, so the 'reference' wind is the estimate made with ALL packets of the scenario (offline,
hindsight). Errors below are therefore distances from a hindsight estimate, not from truth. Nothing here is tuned on BLIND01/02."""
from __future__ import annotations

import json

import numpy as np

from .study import OUT
from .wind import detection_lag_study, estimate_wind, reference_onsets

SCENARIOS = ("CAL01", "BLIND01", "BLIND02")


def angdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + 180) % 360 - 180)


def recovery(scenario: str) -> dict:
    ref = estimate_wind(scenario, 71, window=3)
    onsets = reference_onsets(scenario)
    out = {}
    for o in onsets:
        rows = []
        for lag in (0, 1, 2, 3, 4, 6):
            c = o + lag
            if c > 71:
                continue
            est = estimate_wind(scenario, c)           # online: packets available by c only; error is of its latest step
            rows.append({"steps_after_onset": lag, "dir_error_deg": float(angdiff(est.deg[c], ref.deg[c])), "reported_dir_sd_deg": float(est.deg_sd[c]),
                         "speed_error_ms": float(abs(est.speed[c] - ref.speed[c]))})
        out[str(o)] = rows
    return out


def main() -> None:
    res = {"note": __doc__.strip().splitlines()[0], "reference": "hindsight estimate from all packets (no true wind exists)", "scenarios": {}}
    for sc in SCENARIOS:
        res["scenarios"][sc] = {"detection": detection_lag_study(sc), "recovery": recovery(sc)}
    loco = json.loads((OUT / "loco_cal01.json").read_text())
    fused, prior = loco["heldout_fused"]["per_checkpoint"], loco["physics_only"].get("per_checkpoint", {})
    rows = []
    for c in sorted(fused, key=int):
        row = {"checkpoint": int(c), "wind_shift_in_next_6_steps": any(c_ <= o <= c_ + 6 for c_ in [int(c)] for o in (22, 45)),
               "fused_brier_sum": round(sum(v["brier"] for v in fused[c].values()), 4)}
        if c in prior:
            row["prior_brier_sum"] = round(sum(v["brier"] for v in prior[c].values()), 4)
        rows.append(row)
    res["cal01_per_checkpoint_scores"] = rows
    res["cal01_per_checkpoint_note"] = ("CAL01 shifts begin near steps 22 and 45, so the 18 and 42 checkpoints have a shift inside the forecast horizon. "
                                        "Five checkpoints on one scenario: descriptive, not a significance test.")
    (OUT / "wind_shift_study.json").write_text(json.dumps(res, indent=1))
    for sc, v in res["scenarios"].items():
        print(sc, [(s["reference_onset_step"], s["lag_steps"]) for s in v["detection"]["shifts"]])
    print(json.dumps(rows, indent=1))
    for k, v in res["scenarios"]["CAL01"]["recovery"].items():
        print("CAL01 onset", k, [(r["steps_after_onset"], round(r["dir_error_deg"], 1)) for r in v])


if __name__ == "__main__":
    main()
