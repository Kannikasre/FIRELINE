"""Physics-only baseline submission (no thermal packets used at all; wind from available weather packets only)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from blackout import submission as S
from blackout.forecast import enforce, marginals
from blackout.prior import PriorConfig, build_prior
from blackout.wind import estimate_wind
from fireline.sim.core_env import load_core_env


def physics_only(scenario: str, cfg: PriorConfig | None = None) -> pd.DataFrame:
    frames, prev = [], None
    for c in S.CHECKPOINTS:
        ens = build_prior(estimate_wind(scenario, c), cfg)
        m = enforce(marginals(ens), prev)
        prev = m["affected"]
        frames.append(S.frame(scenario, c, m["burning"], m["affected"], m["new3"], m["new6"]))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    burnable = load_core_env().burnable
    cal = physics_only("CAL01")
    blind = pd.concat([physics_only("BLIND01"), physics_only("BLIND02")], ignore_index=True)
    for df, name, sc in ((cal, "calibration_predictions.csv", ["CAL01"]), (blind, "blackout_predictions.csv", ["BLIND01", "BLIND02"])):
        problems = S.validate(df, sc, burnable)
        print(name, len(df), "problems:", problems or "none")
        if problems:
            raise SystemExit(1)
        S.write(df, name)
