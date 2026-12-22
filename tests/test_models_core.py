"""Phase 2 gate: ignition models, validation design, calibration artefacts."""
import json

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from fireline.core.config import ROOT
from fireline.ml.ignition_models import FEATURES, LogisticIgnition, PhysicsIgnition
from fireline.ml.train_core import load_transitions

M = ROOT / "reports" / "models"
needs = pytest.mark.skipif(not (M / "core_ignition_metrics.json").exists() or not (M / "calibration_cal01.json").exists(),
                           reason="run training and calibration first")


def ref(**kw):
    base = {"fuel_density": 0.5, "moisture": 0.25, "slope_deg": 0.0, "wind_toward_target_ms": 0.0, "distance_m": 100.0}
    base.update(kw)
    return np.array([[base[f] for f in FEATURES]])


@pytest.fixture(scope="module")
def models():
    return (LogisticIgnition.from_json((ROOT / "models" / "core_logistic.json").read_text()),
            PhysicsIgnition.from_json((ROOT / "models" / "core_physics.json").read_text()))


def test_signs_are_physical_for_both_models(models):
    for m in models:
        assert m.proba(ref(wind_toward_target_ms=8))[0] > m.proba(ref(wind_toward_target_ms=-8))[0]   # tailwind > headwind
        assert m.proba(ref(slope_deg=20))[0] > m.proba(ref(slope_deg=-20))[0]                         # uphill > downhill
        assert m.proba(ref(fuel_density=0.9))[0] > m.proba(ref(fuel_density=0.2))[0]                  # more fuel
        assert m.proba(ref(moisture=0.1))[0] > m.proba(ref(moisture=0.4))[0]                          # drier
        assert m.proba(ref(distance_m=100.0))[0] > m.proba(ref(distance_m=141.42))[0]                 # nearer neighbour
        p = m.proba(ref(moisture=np.nan))                                                             # missing input still works
        assert 0 < p[0] < 1


def test_probabilities_are_clipped_to_training_envelope(models):
    for m in models:
        p = m.proba(ref(wind_toward_target_ms=500.0, slope_deg=89.0))
        assert 0 <= p[0] <= 1 and np.isfinite(p).all()


def test_transitions_cleaned_without_leaking_imputation():
    df, info = load_transitions()
    assert info["rows_raw"] == 12120 and info["rows_clean"] == 12000 and info["moisture_missing"] > 0   # NaN kept for in-fold handling
    groups = df.scenario_id.to_numpy()
    for tr, te in GroupKFold(5).split(df, groups=groups):
        assert not set(groups[tr]) & set(groups[te])                                                  # scenario-grouped folds


@needs
def test_ignition_metrics_file_is_consistent_and_honest():
    r = json.loads((M / "core_ignition_metrics.json").read_text())
    lg, base = r["models"]["logistic"], r["models"]["base_rate"]
    assert 0.80 < lg["metrics"]["roc_auc"] < 0.87 and abs(base["metrics"]["roc_auc"] - 0.5) < 0.03
    lo, hi = lg["ci95"]["roc_auc"]
    assert lo < lg["metrics"]["roc_auc"] < hi
    assert lg["metrics"]["ece"] < 0.03                                              # logistic is well calibrated out-of-fold
    assert r["selection"]["selected"] == ("hgb" if r["selection"]["ci95"][0] > 0.01 else "logistic")
    assert "GroupKFold" in r["data"]["validation"]
    imp = r["importance_logistic"]
    assert all(imp[f] > 0 for f in FEATURES[:4])                                    # every physical driver matters out-of-fold
    coef = r["final_logistic_coefficients_per_unit"]
    assert coef["moisture"] < 0 and coef["fuel_density"] > 0 and coef["slope_deg"] > 0 and coef["wind_toward_target_ms"] > 0


@needs
def test_calibration_report_respects_protocol_and_leakage_rule():
    r = json.loads((M / "calibration_cal01.json").read_text())
    assert "available_step <= checkpoint" in r["note"] and "BLIND" in r["note"]
    assert r["orientation_selected"] == "wind_from__rows_north"                  # compass 'from', row axis = north: chosen by data
    hyp = r["orientation_hypotheses"]
    assert min(hyp, key=lambda k: hyp[k]["mean_objective"]) == r["orientation_selected"]
    assert len(r["loco_heldout"]) == 5
    for row in r["loco_heldout"]:
        assert row["auc_affected"] > 0.9 and abs(row["expected_affected_cells"] / row["true_affected_cells"] - 1) < 0.1
    main = r["baselines_heldout"]["learned_logistic_with_estimated_wind (main)"]["mean"]
    nowind = r["baselines_heldout"]["learned_logistic_no_wind"]["mean"]
    assert main["brier_affected"] < nowind["brier_affected"]                     # wind information helps held-out


def test_wind_schedule_never_reads_future_packets():
    from fireline.data.availability import available_packets
    from fireline.sim import wind_est
    raw = wind_est._raw_weather()
    for c in (18, 42):
        used = available_packets(raw, c, "CAL01")
        assert used.available_step.max() <= c
        w18, _ = wind_est.wind_schedule("CAL01", c)
        assert len(w18.speed) == c + 1 and np.isfinite(w18.speed).all() and np.isfinite(w18.deg).all()
    # a packet that arrives after the cutoff cannot change the estimate
    late = raw[(raw.scenario_id == "CAL01") & (raw.available_step > 18)]
    assert len(late) > 100
    wind_est.clean_available_weather.cache_clear()
    base = wind_est.wind_schedule("CAL01", 18)[0].speed.copy()
    poisoned = raw.copy()
    poisoned.loc[late.index, "wind_speed"] = 999.0
    wind_est._raw_weather.cache_clear()
    from unittest import mock
    with mock.patch.object(wind_est, "_raw_weather", return_value=poisoned):
        wind_est.clean_available_weather.cache_clear()
        again = wind_est.wind_schedule("CAL01", 18)[0].speed
    wind_est.clean_available_weather.cache_clear()
    wind_est._raw_weather.cache_clear()
    assert np.allclose(base, again)
