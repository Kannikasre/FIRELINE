"""Fuel parameter table (config/fuels.yaml) as dense lookup arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from fireline.core.config import ROOT

FUELS_YAML = ROOT / "config" / "fuels.yaml"


@dataclass(frozen=True)
class FuelTable:
    r0: np.ndarray
    m_ext: np.ndarray
    burn_min: np.ndarray
    load: np.ndarray
    wind_adj: np.ndarray
    names: tuple[str, ...]
    g: dict[str, float]


def load_fuels(path: Path = FUELS_YAML) -> FuelTable:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = sorted(raw["fuels"])
    if ids != list(range(len(ids))):
        raise ValueError("fuel class ids must be 0..N-1")

    def col(key: str) -> np.ndarray:
        return np.array([float(raw["fuels"][i][key]) for i in ids], dtype=np.float64)

    return FuelTable(
        r0=col("r0_m_min"),
        m_ext=col("m_ext"),
        burn_min=col("burn_min"),
        load=col("load_kg_m2"),
        wind_adj=col("wind_adj"),
        names=tuple(str(raw["fuels"][i]["name"]) for i in ids),
        g={k: float(v) for k, v in raw["global"].items()},
    )
