"""Turn a cleaned terrain run from the Data page into a simulator environment."""
from __future__ import annotations

import numpy as np

from fireline.data import service
from fireline.data.ingest import IngestError
from fireline.data.store import Store
from fireline.sim.core_env import CELL_M, Env

_CACHE: dict[str, tuple[Env, dict]] = {}


def env_from_run(store: Store, run_id: str) -> tuple[Env, dict]:
    if run_id in _CACHE:
        return _CACHE[run_id]
    run = store.get_run(run_id)
    if not run or run["status"] != "done":
        raise IngestError("That cleaning run does not exist or has not finished.")
    layers = service.run_layers(store, run_id)
    need = ("elevation", "fuel_density", "land_cover_code")
    missing = [k for k in need if k not in layers]
    if missing:
        raise IngestError(f"The terrain run has no grid layers for {missing}. Map those fields and keep the 'resample_grid' step on.")

    def arr(k: str) -> np.ndarray:
        return np.array([[np.nan if v is None else v for v in row] for row in layers[k]], dtype=float)
    elev, fuel, cover = arr("elevation"), arr("fuel_density"), arr("land_cover_code")
    moist = arr("fuel_moisture") if "fuel_moisture" in layers else np.full((64, 64), np.nan)
    notes: dict[str, int | str] = {}
    if np.isnan(elev).mean() > 0.05:
        raise IngestError(f"{np.isnan(elev).mean():.0%} of the grid has no elevation; at most 5% can be filled. Upload data covering the whole 6.4 km square.")
    for name, a, default in (("elevation", elev, None), ("fuel_density", fuel, 0.5), ("fuel_moisture", moist, 0.15)):
        n = int(np.isnan(a).sum())
        if n:
            a[np.isnan(a)] = float(np.nanmedian(a)) if not np.isnan(a).all() else default
            notes[f"{name}_cells_filled_with_median"] = n
    cover = np.where(np.isnan(cover), 1, cover).astype(int)
    burnable = (cover != 0) & (fuel > 0)
    if burnable.sum() < 50:
        raise IngestError("Fewer than 50 burnable cells: check the land-cover and fuel mapping.")
    for a in (elev, fuel, moist):
        a.setflags(write=False)
    env = Env(elev, np.clip(fuel, 0, 1), np.clip(moist, 0.01, 0.6), burnable, cover, CELL_M)
    info = {"run": run_id, "burnable_cells": int(burnable.sum()), **notes,
            "note": "Spread uses the ignition model fitted on the Blackout core data; its behaviour on other terrain is not validated."}
    _CACHE[run_id] = (env, info)
    return env, info
