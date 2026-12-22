"""Phase 0 gate: constants and the facts about the Blackout dataset that later phases rely on."""
import pandas as pd
import pytest

from fireline.core.config import (
    ROOT,
    cell_id,
    cell_rowcol,
    load_blackout_config,
    load_sim_constants,
)

RAW = ROOT / "data" / "raw" / "blackout"
needs_data = pytest.mark.skipif(not RAW.exists(), reason="data/raw/blackout not extracted")


def test_cell_id_convention() -> None:
    assert cell_rowcol("C2015") == (31, 31)
    assert cell_id(31, 31) == "C2015"
    assert cell_id(0, 63) == "C0063" and cell_id(63, 63) == "C4095"


def test_blackout_config_matches_grid() -> None:
    c, b = load_sim_constants(), load_blackout_config()
    assert (c.rows, c.cols, c.cell_size_m, c.step_minutes) == (64, 64, 100, 10)
    assert b["checkpoints"] == [18, 30, 42, 54, 66] and b["horizons_steps"] == [3, 6]


@needs_data
def test_dataset_matches_config() -> None:
    b = load_blackout_config()
    cat = pd.read_csv(RAW / "scenario_catalog.csv")
    assert set(cat.scenario_id) == set(b["scenarios"])
    assert (cat.initial_ignition_cell == b["ignition_cell"]).all()
    assert (cat.last_truth_step == b["last_step"]).all()
    cps = pd.read_csv(RAW / "checkpoints.csv")
    assert sorted(cps.cutoff_step.unique()) == b["checkpoints"]


@needs_data
def test_terrain_geometry_matches_cell_ids() -> None:
    t = pd.read_csv(RAW / "core_reference" / "terrain.csv").drop_duplicates()
    assert t.cell_id.is_unique and len(t) == 64 * 64
    rc = t.cell_id.map(cell_rowcol)
    assert (rc.map(lambda x: x[0]) * 100 == t.y_m).all()
    assert (rc.map(lambda x: x[1]) * 100 == t.x_m).all()


@needs_data
def test_truth_rules() -> None:
    t = pd.read_csv(RAW / "calibration_truth.csv")
    assert len(t) == 5 * 4096
    assert (t.burning_now <= t.affected_now).all()
    assert (t[t.burnable == 0][["burning_now", "affected_now", "new_affected_6"]].sum() == 0).all()
    assert (t.new_affected_3 <= t.new_affected_6).all()
    a = t.pivot(index="cell_id", columns="cutoff_step", values="affected_now")
    assert (a.diff(axis=1).dropna(axis=1) >= 0).all().all()  # affected never reverts
