"""Loads the single simulation configuration (config/sim.yaml)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SIM_YAML = ROOT / "config" / "sim.yaml"


@dataclass(frozen=True)
class SimConstants:
    rows: int
    cols: int
    cell_size_m: float
    step_minutes: int
    episode_hours: int

    @property
    def steps_per_episode(self) -> int:
        return self.episode_hours * 60 // self.step_minutes


def load_sim_constants(path: Path = SIM_YAML) -> SimConstants:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SimConstants(
        rows=int(raw["grid"]["rows"]),
        cols=int(raw["grid"]["cols"]),
        cell_size_m=float(raw["grid"]["cell_size_m"]),
        step_minutes=int(raw["time"]["step_minutes"]),
        episode_hours=int(raw["time"]["episode_hours"]),
    )


def cell_id(row: int, col: int, cols: int = 64) -> str:
    """Cell id convention `Cxxxx` = row * 64 + col (row from y_m/100, col from x_m/100)."""
    return f"C{row * cols + col:04d}"


def cell_rowcol(cid: str, cols: int = 64) -> tuple[int, int]:
    n = int(cid[1:])
    return divmod(n, cols)


def load_blackout_config(path: Path = SIM_YAML) -> dict:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8"))["blackout"])
