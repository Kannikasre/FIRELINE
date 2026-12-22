"""Phase 3 gate: no future leakage, Blackout invariants, submission validity, estimator sanity."""
import itertools
import re
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from blackout import obs, pipeline, reliability, wind
from blackout import submission as S
from blackout.forecast import enforce, marginals
from blackout.fusion import FusionConfig, fuse, prepare_readings
from blackout.prior import PriorConfig, build_prior
from fireline.core.config import ROOT
from fireline.sim import wind_est
from fireline.sim.core_env import load_core_env

needs_models = pytest.mark.skipif(not (ROOT / "models" / "core_logistic.json").exists(), reason="run training/calibration first")
pytestmark = needs_models
SMALL = PriorConfig(members=40, groups=8)


def clear_caches():
    obs.available_thermal.cache_clear()
    wind_est.clean_available_weather.cache_clear()


@pytest.fixture(scope="module")
def model():
    return pipeline.fit_obs_model(obs.CHECKPOINTS, reliability.RelConfig(), SMALL)


# ------------------------------------------------------------------ leakage
def test_every_data_path_goes_through_the_availability_function():
    """Structural check: the only readers of the raw packet files are the two cached accessors, and they filter by availability."""
    src = Path(ROOT / "src" / "blackout")
    for f in src.glob("*.py"):
        text = f.read_text()
        for m in re.finditer(r"_raw_(thermal|weather)\(\)", text):
            line = text[: m.start()].count("\n")
            window = "\n".join(text.splitlines()[max(line - 6, 0): line + 6])
            assert "available_packets" in window or "def _raw_" in window or f.name == "study.py", (f.name, line)
    assert "available_packets(_raw_thermal()" in (src / "obs.py").read_text()
    assert "available_packets(raw, cutoff" in (ROOT / "src" / "fireline" / "sim" / "wind_est.py").read_text()


@pytest.mark.parametrize("scenario", ["CAL01", "BLIND01", "BLIND02"])
@pytest.mark.parametrize("cutoff", [18, 42, 66])
def test_inputs_never_contain_packets_from_after_the_cutoff(scenario, cutoff):
    th = obs.available_thermal(scenario, cutoff)
    assert th.available_step.max() <= cutoff and th.event_step.max() <= cutoff
    w = wind_est.clean_available_weather(scenario, cutoff)
    assert w.available_step.max() <= cutoff
    est = wind.estimate_wind(scenario, cutoff)
    assert len(est.deg) == cutoff + 1


def test_poisoning_late_packets_changes_nothing(model):
    """Set every packet that arrives after the cutoff to extreme values: the forecast must be bit-identical."""
    c = 30
    cfg = FusionConfig(prior=SMALL)
    clear_caches()
    base = fuse("CAL01", c, model, cfg)
    raw_t, raw_w = obs._raw_thermal().copy(), wind_est._raw_weather().copy()
    late_t, late_w = raw_t.available_step > c, raw_w.available_step > c
    assert late_t.sum() > 1000 and late_w.sum() > 100
    raw_t.loc[late_t, "thermal_value"] = 1.0
    raw_t.loc[late_t, "thermal_unit"] = "fraction"
    raw_w.loc[late_w, ["wind_speed", "wind_from_deg"]] = [40.0, 5.0]
    clear_caches()
    with mock.patch.object(obs, "_raw_thermal", return_value=raw_t), mock.patch.object(wind_est, "_raw_weather", return_value=raw_w):
        poisoned = fuse("CAL01", c, model, cfg)
    clear_caches()
    for k in base.marg:
        assert np.array_equal(base.marg[k], poisoned.marg[k]), k
    assert base.n_readings == poisoned.n_readings


def test_observation_model_labels_never_use_a_held_out_checkpoint():
    cal = obs.available_thermal("CAL01", 72)
    lab = obs.label_readings(cal, [18, 30, 42, 54]).to_numpy()
    at66 = lab[(cal.event_step == 66).to_numpy()]
    # step 66 is the held-out checkpoint: its own truth is unusable, so no 'unaffected' or 'burning' label may exist there. The only
    # label allowed is 'burnt out' (2), implied by a cell already affected at the allowed checkpoint 54, which is 12 steps earlier.
    assert set(np.unique(at66[np.isfinite(at66)])) <= {2.0}
    full = obs.label_readings(cal, obs.CHECKPOINTS).to_numpy()
    assert np.isfinite(full[(cal.event_step == 66).to_numpy()]).any()
    # burnt-out labels need a 12-step margin after an affected checkpoint
    z = (full == 2) & (cal.event_step.to_numpy() % 6 != 0)
    assert (cal.event_step.to_numpy()[z] >= 18 + 12).all()


# ------------------------------------------------------------------ invariants on a real fused run
def test_fused_probabilities_satisfy_all_blackout_invariants(model):
    cfg = FusionConfig(prior=SMALL)
    res = pipeline.run_scenario("BLIND01", model, cfg)
    df = pipeline.to_frame("BLIND01", res)
    burnable = load_core_env().burnable
    assert S.validate(df, ["BLIND01"], burnable) == []
    areas = [res[c].marg["affected"].sum() for c in S.CHECKPOINTS]
    assert all(b >= a for a, b in itertools.pairwise(areas))
    for r in res.values():
        assert np.isfinite(np.stack(list(r.marg.values()))).all()
        assert (r.ess[burnable] >= 1).all()


def test_blacked_out_cells_fall_back_to_the_prior_with_wide_uncertainty(model):
    cfg = FusionConfig(prior=SMALL)
    rt = obs.available_thermal("CAL01", 42)
    cell = rt.cell_id.str[1:].astype(int)
    row, col = cell // 64, cell % 64
    rt = rt[~((row >= 14) & (row < 50) & (col >= 14) & (col < 50))]          # take every sensor out of the centre of the grid
    r = fuse("CAL01", 42, model, cfg, packets=rt)
    far = (r.coverage_radius > 12) & load_core_env().burnable
    assert far.sum() > 50
    # no reading within the kernel => weights are uniform => posterior marginals equal the prior's
    k = 3 * cfg.length
    dark = (r.coverage_radius > max(k, 12)) & load_core_env().burnable
    for key in ("affected", "burning"):
        assert np.allclose(r.marg[key][dark], r.prior_marg[key][dark], atol=1e-9)
    assert np.allclose(r.ess[dark], r.ens.M)


# ------------------------------------------------------------------ submission validator rejects each kind of defect
def valid_frame():
    b = load_core_env().burnable
    z = np.where(b, 0.1, 0.0)
    return pd.concat([S.frame(s, c, z * 0.5, z, z * 0.5, z * 0.8) for s in ("BLIND01", "BLIND02") for c in S.CHECKPOINTS], ignore_index=True)


def test_validator_accepts_valid_and_rejects_every_defect():
    b = load_core_env().burnable
    df = valid_frame()
    assert S.validate(df, ["BLIND01", "BLIND02"], b) == []
    cases = {
        "NaN": lambda d: d.assign(p_affected_now=d.p_affected_now.where(d.index != 5)),
        "range": lambda d: d.assign(p_burning_now=d.p_burning_now.where(d.index != 5, 1.2)),
        "rows": lambda d: d.iloc[:-1],
        "dup": lambda d: pd.concat([d, d.iloc[:1]]),
        "new6<new3": lambda d: d.assign(p_new_affected_3=d.p_new_affected_6 + 0.05),
        "burning>affected": lambda d: d.assign(p_burning_now=d.p_affected_now + 0.01),
        "new>unaffected": lambda d: d.assign(p_affected_now=0.99, p_burning_now=0.0),
        "unburnable": lambda d: d.assign(p_new_affected_3=np.where(d.cell_id == f"C{np.flatnonzero(~b.ravel())[0]:04d}", 0.2, d.p_new_affected_3),
                                         p_new_affected_6=np.where(d.cell_id == f"C{np.flatnonzero(~b.ravel())[0]:04d}", 0.3, d.p_new_affected_6)),
        "decreasing": lambda d: d.assign(p_affected_now=np.where((d.cutoff_step == 66) & b.ravel()[d.cell_id.str[1:].astype(int)], 0.05, d.p_affected_now),
                                         p_burning_now=0.01),
        "columns": lambda d: d.rename(columns={"p_burning_now": "x"}),
    }
    for name, f in cases.items():
        assert S.validate(f(df.copy()), ["BLIND01", "BLIND02"], b), name


def test_written_submission_files_validate():
    b = load_core_env().burnable
    for name, sc in (("blackout_predictions.csv", ["BLIND01", "BLIND02"]), ("calibration_predictions.csv", ["CAL01"])):
        f = ROOT / "submission" / name
        if not f.exists():
            pytest.skip("run scripts/run_blackout.py first")
        df = pd.read_csv(f)
        assert S.validate(df, sc, b) == []
        assert len(df) == len(sc) * 5 * 4096


# ------------------------------------------------------------------ estimators
def test_wind_estimate_tracks_known_phases_and_flags_uncertainty():
    e = wind.estimate_wind("CAL01", 30)
    assert abs(wind.angdiff(e.deg[8], 73)) < 15 and abs(wind.angdiff(e.deg[28], 190)) < 20
    assert 5 < e.speed[10] < 10
    assert e.deg_sd[5] < 8 and e.n[5] > 10


@pytest.mark.parametrize("scenario", ["CAL01", "BLIND01", "BLIND02"])
def test_shift_detection_lag_is_short(scenario):
    r = wind.detection_lag_study(scenario)
    assert len(r["shifts"]) == 2
    assert all(s["lag_steps"] is not None and s["lag_steps"] <= 4 for s in r["shifts"])


def test_online_bias_detection_finds_the_drifting_source(model):
    _est, ens = pipeline.get_prior("CAL01", 30, SMALL)
    rd = obs.available_thermal("CAL01", 30)
    _, tab = reliability.estimate_offsets(rd, reliability.prior_unaffected(ens, rd.row.to_numpy(), rd.col.to_numpy(), rd.event_step.to_numpy()), model, reliability.RelConfig())
    bad = tab[(tab.source == "DRONE_B") & (tab.window_start == 24)].offset_window.iloc[0]
    healthy = tab[(tab.window_start <= 18) & tab.offset_window.notna()].offset_window.abs()
    assert bad > 0.1 and healthy.max() < 0.06


def test_stronger_reliability_weight_for_clean_than_for_biased_readings(model):
    _est, ens = pipeline.get_prior("CAL01", 30, SMALL)
    rd, _tab = prepare_readings(obs.available_thermal("CAL01", 30), ens, model, reliability.RelConfig())
    mask = (rd.source_id == "DRONE_B") & (rd.event_step // 6 * 6 == 24)
    assert rd.r[mask].mean() < rd.r[(rd.source_id == "DRONE_A") & (rd.event_step < 18)].mean() - 0.1


def test_enforce_repairs_violations():
    b = load_core_env().burnable
    rng = np.random.default_rng(0)
    m = {k: rng.random((64, 64)) for k in ("burning", "affected", "new3", "new6")}
    prev = rng.random((64, 64)) * 0.5
    e = enforce(m, prev)
    assert (e["affected"][b] >= prev[b] - 1e-12).all() and (e["burning"] <= e["affected"] + 1e-12).all()
    assert (e["new3"] <= e["new6"] + 1e-12).all() and (e["new6"] <= 1 - e["affected"] + 1e-12)[b].all()
    assert all((v[~b] == 0).all() for v in e.values())
    assert replace(FusionConfig()).length > 0
    assert marginals(build_prior(wind.estimate_wind("CAL01", 18), SMALL))["affected"].shape == (64, 64)
