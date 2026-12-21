"""Tests for the real-data pipeline and saved models. Model tests skip nothing: they require the artefacts built by
scripts/build_fpa_dataset.py and scripts/train_fpa_models.py."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from fireline.data.fpa_fod import ACRE_HA, LARGE_ACRES, TEST_YEARS, TRAIN_YEARS, VALID_YEARS, clean, split

ROOT = Path(__file__).resolve().parents[1]


def _frame(n=6):
    return pd.DataFrame({
        "FOD_ID": range(n), "FIRE_YEAR": [1995, 2005, 2011, 2014, 2014, 1995], "DISCOVERY_DATE": [2449800.5, 2453500.5, 2455800.5, 2456800.5, 2456800.5, 2449800.5],
        "DISCOVERY_DOY": [1] * n, "DISCOVERY_TIME": [None] * n, "STAT_CAUSE_DESCR": ["Arson"] * n, "CONT_DATE": [None] * n,
        "FIRE_SIZE": [1.0, 150.0, 0.0, 100.0, 5.0, 2.0], "FIRE_SIZE_CLASS": list("ABCDEF"), "LATITUDE": [40.0, 40.0, 40.0, 40.0, 10.0, 40.0],
        "LONGITUDE": [-100.0] * n, "OWNER_DESCR": ["PRIVATE"] * n, "STATE": ["CA"] * n})


def test_clean_drops_bad_rows_and_reports_counts():
    d, q = clean(_frame())
    assert q["dropped_nonpositive_size"] == 1 and q["dropped_bad_geo"] == 1   # size 0 row, latitude 10 row
    assert q["rows_raw"] == 6 and q["rows_clean"] == len(d)


def test_large_threshold_and_units():
    d, _ = clean(_frame())
    assert set(d.loc[d.FIRE_SIZE >= LARGE_ACRES, "large"]) == {1} and set(d.loc[d.FIRE_SIZE < LARGE_ACRES, "large"]) == {0}
    assert np.allclose(d.hectares, d.FIRE_SIZE * ACRE_HA)


def test_year_splits_are_disjoint_and_ordered():
    assert TRAIN_YEARS[1] < VALID_YEARS[0] and VALID_YEARS[1] < TEST_YEARS[0]
    d, _ = clean(_frame())
    s = split(d)
    ids = [set(v.FOD_ID) for v in s.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert s["train"].year.max() <= TRAIN_YEARS[1] and s["test"].year.min() >= TEST_YEARS[0]


def test_saved_metrics_are_probabilities_and_beat_trivial_baseline():
    m = json.loads((ROOT / "reports/models/tabular_metrics.json").read_text())
    assert m["test_years"] == list(TEST_YEARS)
    for k in ("A_vulnerability", "B_ignition_occurrence"):
        r = m[k]["model"]
        assert 0.5 < r["roc_auc"] <= 1 and r["roc_auc_ci95"][0] <= r["roc_auc"] <= r["roc_auc_ci95"][1]
        assert 0 <= r["ece"] <= 1 and all(0 <= p["observed"] <= 1 for p in r["reliability"])


def test_vulnerability_model_loads_and_predicts_valid_probabilities():
    b = pickle.load(open(ROOT / "models/vulnerability_hgb.pkl", "rb"))
    x = pd.DataFrame({"lat": [34.0, 45.0], "lon": [-118.0, -110.0], "doy": [200, 100], "cause": [b["categories"]["cause"].index("Lightning"), 0],
                      "owner": [0, 0], "STATE": [0, 0]})
    p = b["iso"].predict(b["model"].predict_proba(x[b["features"]])[:, 1])
    assert ((p > 0) & (p < 1)).all()


def test_image_control_is_reported():
    m = json.loads((ROOT / "reports/models/image_metrics.json").read_text())
    for k in ("given_split", "grouped_split"):
        assert "location_only" in m[k] and "cnn" in m[k]
