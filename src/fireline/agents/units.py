"""Unit types (config/fleet.yaml), unit state and assignments."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from fireline.core.config import ROOT

FLEET_YAML = ROOT / "config" / "fleet.yaml"


@dataclass(frozen=True)
class UnitType:
    name: str
    kind: str  # ground | dozer | air
    action: str  # attack | break
    speed: float
    max_slope_tan: float
    tank: int
    capacity: int
    range: int
    cooldown: int
    refill: int
    water_per_cell: int
    buffer: int


@dataclass(frozen=True)
class Assignment:
    unit_id: int
    kind: str  # attack | break | refill | hold
    cell: tuple[int, int] | None = None
    cells: tuple[tuple[int, int], ...] = ()
    reason: str = ""
    eta_steps: float = 0.0
    alternatives: tuple[str, ...] = ()


@dataclass
class Unit:
    id: int
    type: UnitType
    pos: tuple[int, int]
    tank: int
    cooldown_left: int = 0
    refill_left: int = 0
    suspended: bool = False
    status: str = "idle"
    path: list[tuple[int, int]] = field(default_factory=list)
    assignment: Assignment | None = None
    distance_m: float = 0.0
    actions: int = 0
    water_used: int = 0
    busy_steps: int = 0
    steps_alive: int = 0


def load_types(path: Path = FLEET_YAML) -> tuple[dict[str, UnitType], dict[str, int]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    types = {n: UnitType(name=n, **v) for n, v in raw["types"].items()}
    return types, {k: int(v) for k, v in raw["default_fleet"].items()}


def build_units(
    composition: dict[str, int], positions: list[tuple[int, int]], types: dict[str, UnitType]
) -> list[Unit]:
    units: list[Unit] = []
    for name in sorted(composition):
        for _ in range(composition[name]):
            i = len(units)
            units.append(Unit(i, types[name], positions[i % len(positions)], types[name].tank))
    return units
