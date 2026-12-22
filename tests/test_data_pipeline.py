"""Phase 1 gate: cleaning, detection, ingest robustness, leakage, upload API."""
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from fireline.core.config import ROOT
from fireline.data import ingest
from fireline.data.availability import LeakageError, assert_no_leakage, available_packets
from fireline.data.detect import analyse
from fireline.data.ingest import IngestError
from fireline.data.pipeline import DEFAULT_STEPS, StepConfig, run_pipeline
from fireline.data.schema import Mapping

RAW = ROOT / "data" / "raw" / "blackout"
needs_data = pytest.mark.skipif(not RAW.exists(), reason="Blackout data not extracted")


def mapping_for(df, role, unit_cols=None):
    a = analyse(df)
    cols = {s["column"]: s["field"] for s in a["suggestions"] if s["field"]}
    return Mapping(role, cols, {}, unit_cols or {})


# ------------------------------------------------------------------ cleaning on the supplied dirty files
@needs_data
def test_terrain_cleaning_counts_and_idempotence():
    df = pd.read_csv(RAW / "core_reference" / "terrain.csv")
    m = mapping_for(df, "terrain", {"elevation": "elevation_unit"})
    r = run_pipeline(df, m, DEFAULT_STEPS["terrain"])
    log = {(e["step"], e["field"], e["action"]): e["n"] for e in r.log}
    assert len(r.df) == 4096 and r.df.cell_id.is_unique
    assert log[("deduplicate", "*", "exact_duplicate_rows_removed")] == 90
    assert log[("invalidate_sentinels", "fuel_density", "sentinel_to_missing")] == 71
    assert log[("normalise_units", "elevation", "converted_to_m")] == 180
    assert r.df.elevation.max() < 3000                       # feet converted
    assert r.df.fuel_density.between(0, 1).all() and r.df.fuel_moisture.notna().all()
    assert (r.df["fuel_density__imputed"] > 0).sum() == 70   # flagged, never silent
    assert np.isfinite(np.array([[np.nan if v is None else v for v in row] for row in r.layers["elevation"]])).all()
    # idempotent: cleaning the cleaned table (units now canonical) changes nothing
    clean = r.df.drop(columns=["_touch"])
    m2 = Mapping("terrain", {c: c for c in clean.columns if c in m.columns.values()}, {}, {"elevation": "elevation_unit"})
    r2 = run_pipeline(clean, m2, [s for s in DEFAULT_STEPS["terrain"] if s.name != "impute"])
    assert len(r2.df) == len(clean) and all(e["action"] != "converted_to_m" for e in r2.log)
    pd.testing.assert_series_equal(r2.df.elevation, clean.elevation)


@needs_data
def test_weather_packets_cleaning():
    df = pd.read_csv(RAW / "weather_packets.csv")
    m = mapping_for(df, "weather", {"wind_speed": "speed_unit"})
    r = run_pipeline(df, m, DEFAULT_STEPS["weather"])
    assert len(r.df) == df.packet_id.nunique() == 3916
    assert r.df.wind_from_deg.dropna().between(0, 360).all()
    assert r.df.humidity_pct.dropna().between(0, 100).all()
    assert r.df.wind_speed.dropna().between(0, 70).all()
    raw_kmh = df[df.speed_unit == "km/h"].drop_duplicates("packet_id")
    cleaned = r.df.set_index("packet_id").loc[raw_kmh.packet_id[raw_kmh.wind_speed.between(0, 150)].iloc[:20]]
    ref = raw_kmh.set_index("packet_id").loc[cleaned.index, "wind_speed"] / 3.6
    ok = cleaned.wind_speed.notna() & (r.df.set_index("packet_id").loc[cleaned.index, "wind_speed__imputed"] == 0)
    assert np.allclose(cleaned.wind_speed[ok], ref[ok], atol=1e-3)


@needs_data
def test_thermal_cleaning_never_invents_readings():
    df = pd.read_csv(RAW / "thermal_packets.csv")
    m = mapping_for(df, "thermal", {"thermal_value": "thermal_unit"})
    r = run_pipeline(df, m, DEFAULT_STEPS["thermal"])
    assert len(r.df) == 59179
    assert r.df.thermal_value.dropna().between(0, 1).all()
    assert "thermal_value__imputed" not in r.df and r.df.thermal_value.isna().sum() > 3000


def test_temporal_impute_is_circular_and_per_scenario():
    rows = []
    for sc, base in (("A", 350.0), ("B", 100.0)):
        for t, d in enumerate([base, np.nan, 10.0 if sc == "A" else 100.0]):
            rows.append({"scenario_id": sc, "station_id": "S1", "event_step": t, "wind_from_deg": d, "wind_speed": 5.0})
    df = pd.DataFrame(rows)
    m = Mapping("weather", {c: c for c in df.columns})
    r = run_pipeline(df, m, [StepConfig("impute", True, {"gap_limit": 2, "fallback": "none"})]).df
    a = r[(r.scenario_id == "A") & (r.event_step == 1)].wind_from_deg.iloc[0]
    b = r[(r.scenario_id == "B") & (r.event_step == 1)].wind_from_deg.iloc[0]
    assert a == pytest.approx(0.0, abs=1.0) or a == pytest.approx(360.0, abs=1.0)   # between 350 and 10, not 180
    assert b == pytest.approx(100.0, abs=0.01)


def test_gap_limit_leaves_large_gaps_missing():
    df = pd.DataFrame({"station_id": "S1", "event_step": range(8), "wind_speed": [5, np.nan, np.nan, np.nan, np.nan, 5, 5, 5.0]})
    m = Mapping("weather", {c: c for c in df.columns})
    r = run_pipeline(df, m, [StepConfig("impute", True, {"gap_limit": 2, "fallback": "none"})])
    assert r.df.wind_speed.isna().sum() == 4   # a 4-sample gap exceeds the limit: nothing in it is filled
    assert any(e["action"] == "left_missing" for e in r.log)


# ------------------------------------------------------------------ leakage
@needs_data
def test_no_packet_after_cutoff_is_ever_returned():
    for f in ("thermal_packets.csv", "weather_packets.csv"):
        df = pd.read_csv(RAW / f)
        for c in (18, 30, 42, 54, 66):
            av = available_packets(df, c, "BLIND01")
            assert (av.available_step <= c).all() and len(av) > 0
            assert (av.scenario_id == "BLIND01").all()
    with pytest.raises(LeakageError):
        assert_no_leakage(df, 18)


@needs_data
def test_checkpoint_clean_run_uses_only_available(tmp_path, monkeypatch):
    from fireline.api import data_routes as dr
    monkeypatch.setenv("FIRELINE_STORE", str(tmp_path))
    dr.reset_state()
    store, jobs = dr.state()
    df = store.table("bo-thermal")
    from fireline.data import service
    rid = service.start_clean(store, jobs, "bo-thermal", None, {"scenario_id": "BLIND02", "cutoff_step": 30})
    for _ in range(300):
        r = store.get_run(rid)
        if r["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert r["status"] == "done", r["error"]
    out = service.run_table(store, rid)
    assert out.available_step.max() <= 30 and set(out.scenario_id) == {"BLIND02"}
    expected = df[(df.scenario_id == "BLIND02") & (df.available_step <= 30)].drop_duplicates("packet_id")
    assert len(out) == len(expected)
    dr.reset_state()


# ------------------------------------------------------------------ detection
@needs_data
@pytest.mark.parametrize("f,role", [("core_reference/terrain.csv", "terrain"), ("weather_packets.csv", "weather"),
                                    ("thermal_packets.csv", "thermal"), ("core_reference/historical_transitions.csv", "transitions"),
                                    ("core_reference/resources.csv", "resources"), ("calibration_truth.csv", "truth")])
def test_role_detection(f, role):
    assert analyse(pd.read_csv(RAW / f))["role"]["role"] == role


def test_unit_guess_from_values_and_names():
    df = pd.DataFrame({"windspeed_kmh": [30, 40, 55], "wdir": [10, 200, 300], "rh": [30, 50, 60]})
    a = {s["column"]: s for s in analyse(df)["suggestions"]}
    assert a["windspeed_kmh"]["field"] == "wind_speed" and a["windspeed_kmh"]["unit"] == "km/h"
    assert a["wdir"]["field"] == "wind_from_deg" and a["rh"]["field"] == "humidity_pct"


# ------------------------------------------------------------------ ingest robustness (deliberately broken files)
def test_semicolon_and_decimal_file():
    r = ingest.read_bytes("x.csv", b"cell_id;elevation;fuel_density\nC0001;100;0.5\nC0002;110;0.6\n")
    assert list(r.df.columns) == ["cell_id", "elevation", "fuel_density"] and r.delimiter == ";"


def test_empty_and_header_only_files():
    with pytest.raises(IngestError, match="empty"):
        ingest.read_bytes("e.csv", b"   \n")
    with pytest.raises(IngestError):
        ingest.read_bytes("h.csv", b"a,b,c\n")


def test_mixed_encoding_does_not_crash():
    raw = "station,note\nS1,caf\u00e9\nS2,ok\n".encode("cp1252") + b"S3,\x81\x8d\n"
    r = ingest.read_bytes("m.csv", raw)
    assert len(r.df) == 3 and any("Windows-1252" in n or "Latin-1" in n for n in r.notes)


def test_ragged_rows_are_skipped_and_reported():
    r = ingest.read_bytes("r.csv", b"a,b,c\n1,2,3\n4,5\n6,7,8,9,10\n7,8,9\n")
    assert len(r.df) >= 2 and any("malformed" in n for n in r.notes)


def test_garbage_and_bad_json():
    with pytest.raises(IngestError):
        ingest.read_bytes("g.json", b"{not json")
    with pytest.raises(IngestError, match="Unsupported"):
        ingest.read_bytes("g.exe", b"MZ\x90\x00")
    with pytest.raises(IngestError):
        ingest.read_archive(b"this is not a zip")


def test_geojson_and_json_records():
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [77.1, 11.4]}, "properties": {"temp": 30}}]}
    r = ingest.read_bytes("p.geojson", json.dumps(gj).encode())
    assert {"lat", "lon", "temp"} <= set(r.df.columns)
    assert len(ingest.read_bytes("p.json", b'[{"a":1},{"a":2}]').df) == 2


def test_zip_path_traversal_and_junk_skipped():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../evil.csv", "a,b\n1,2\n")
        z.writestr("/abs/evil.csv", "a,b\n1,2\n")
        z.writestr("good/ok.csv", "a,b\n1,2\n3,4\n")
        z.writestr("__MACOSX/._ok.csv", "x")
        z.writestr("run.exe", b"MZ")
    tables, warns = ingest.read_archive(buf.getvalue())
    assert list(tables) == ["good/ok.csv"]
    assert sum("unsafe" in w for w in warns) == 3 and any("run.exe" in w for w in warns)


def test_safe_name_strips_paths():
    assert ingest.safe_name("../../etc/passwd") == "passwd"
    assert ingest.safe_name("C:\\x\\y z.csv") == "y_z.csv"


# ------------------------------------------------------------------ API end to end
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fireline.api import data_routes as dr
    from fireline.api.app import app
    monkeypatch.setenv("FIRELINE_STORE", str(tmp_path))
    dr.reset_state()
    with TestClient(app) as c:
        yield c
    dr.reset_state()


def wait_run(c, rid):
    for _ in range(300):
        r = c.get(f"/api/data/runs/{rid}").json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def made_up_terrain() -> bytes:
    rng = np.random.default_rng(1)
    rows = []
    for r in range(64):
        for c in range(64):
            rows.append({"easting": c * 100, "northing": r * 100, "alt_ft": round((3000 + 40 * r + 25 * np.sin(c / 5) * 10) , 1),
                         "vegetation_density": -999 if rng.random() < 0.02 else round(float(rng.uniform(0, 1)), 3),
                         "moisture": None if rng.random() < 0.03 else round(float(rng.uniform(0.1, 0.4)), 3),
                         "land_cover": rng.choice(["forest", "grass", "shrub", "rock"])})
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_library_has_builtin_and_blocks_delete(client):
    lib = client.get("/api/data/datasets").json()
    assert {"bo-terrain", "bo-thermal"} <= {d["id"] for d in lib}
    assert all(d["quality"] is not None for d in lib)
    assert client.delete("/api/data/datasets/bo-terrain").status_code == 409


def test_upload_map_clean_environment_flow(client):
    r = client.put("/api/data/upload", params={"filename": "my made up terrain.csv"}, content=made_up_terrain())
    assert r.status_code == 201, r.text
    ds = r.json()["created"][0]
    d = client.get(f"/api/data/datasets/{ds['id']}").json()
    assert d["detection"]["role"]["role"] == "terrain"
    sug = {s["column"]: s for s in d["detection"]["suggestions"]}
    assert sug["alt_ft"]["field"] == "elevation" and sug["alt_ft"]["unit"] == "ft"
    assert d["profile"]["sentinel_cells"] > 0 and d["profile"]["spatial"]["coverage"] == 1.0
    mp = d["mapping"]
    assert mp["units"]["elevation"] == "ft"
    assert client.put(f"/api/data/datasets/{ds['id']}/mapping", json=mp).status_code == 200
    rid = client.post(f"/api/data/datasets/{ds['id']}/clean", json={}).json()["run_id"]
    run = wait_run(client, rid)
    assert run["status"] == "done", run["error"]
    assert run["report"]["rows_after"] == 4096 and run["report"]["after"]["quality_score"] > run["report"]["before"]["quality_score"]
    env = client.post("/api/data/environment", json={"terrain_run": rid}).json()
    elev = np.array(env["layers"]["elevation"])
    assert elev.shape == (64, 64) and 1000 < elev.max() < 1800 and env["lineage"]["slope_deg"]["run"] == rid   # feet converted to metres
    assert client.post(f"/api/data/datasets/{ds['id']}/duplicate").status_code == 201
    assert client.delete(f"/api/data/datasets/{ds['id']}").status_code == 200
    assert client.get(f"/api/data/datasets/{ds['id']}").status_code == 404


def test_broken_uploads_give_readable_errors_never_500(client):
    cases = {"empty.csv": b"", "blank.csv": b"\n\n", "hdr.csv": b"a,b\n", "bad.json": b"{oops", "x.bin": b"\x00\x01\x02",
             "fake.zip": b"PK\x03\x04garbage"}
    for name, body in cases.items():
        r = client.put("/api/data/upload", params={"filename": name}, content=body)
        assert r.status_code in (422, 413), (name, r.status_code, r.text)
        assert isinstance(r.json()["detail"], str) and r.json()["detail"]


def test_missing_column_file_still_profiles_and_cleans(client):
    csv = b"cell_id,elevation\nC0001,100\nC0002,-999\nC0002,-999\n"
    ds = client.put("/api/data/upload", params={"filename": "partial.csv"}, content=csv).json()["created"][0]
    mp = client.get(f"/api/data/datasets/{ds['id']}").json()["mapping"]
    mp["role"] = "terrain"
    client.put(f"/api/data/datasets/{ds['id']}/mapping", json=mp)
    run = wait_run(client, client.post(f"/api/data/datasets/{ds['id']}/clean", json={}).json()["run_id"])
    assert run["status"] == "done" and run["report"]["rows_after"] == 2
    env = client.post("/api/data/environment", json={"terrain_run": run["id"]})
    assert env.status_code == 422 and "fuel_density" in env.json()["detail"]


def test_invalid_mapping_and_step_rejected(client):
    ds = client.put("/api/data/upload", params={"filename": "a.csv"}, content=b"a,b\n1,2\n").json()["created"][0]
    assert client.put(f"/api/data/datasets/{ds['id']}/mapping", json={"role": "terrain", "columns": {"zzz": "elevation"}}).status_code == 422
    assert client.put(f"/api/data/datasets/{ds['id']}/mapping", json={"role": "nope", "columns": {}}).status_code == 422
    assert client.post(f"/api/data/datasets/{ds['id']}/clean", json={"steps": [{"name": "rm_rf"}]}).status_code == 422


def test_ws_progress_and_packet_view(client):
    rid = client.post("/api/data/datasets/bo-weather/clean", json={}).json()["run_id"]
    with client.websocket_connect(f"/api/data/ws/runs/{rid}") as ws:
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m["status"] in ("done", "failed"):
                break
    assert msgs[-1]["status"] == "done" and msgs[-1]["progress"] == 1.0
    v = client.get("/api/data/datasets/bo-thermal/packets", params={"scenario_id": "CAL01", "cutoff": 30}).json()
    assert v["max_available_step"] <= 30 and v["available"] > 0 and v["withheld_future_or_late"] > 0
    assert v["measured_before_cutoff_but_arrived_late"] > 0


def test_templates_roundtrip(client):
    body = {"name": "my-weather", "mapping": {"role": "weather", "columns": {"ws": "wind_speed"}, "units": {"wind_speed": "km/h"}}}
    assert client.post("/api/data/templates", json=body).status_code == 201
    assert any(t["name"] == "my-weather" for t in client.get("/api/data/templates").json())


@needs_data
def test_builtin_automapping_finds_per_row_units_and_converts_only_those_rows():
    """Regression: pandas 3 reads text as 'str', which once hid the unit column and converted EVERY row."""
    from fireline.data import service
    exp = {"terrain.csv": ("core_reference/terrain.csv", "terrain", "elevation", "ft", 180),
           "weather_packets.csv": ("weather_packets.csv", "weather", "wind_speed", "km/h", None),
           "thermal_packets.csv": ("thermal_packets.csv", "thermal", "thermal_value", "pct", None)}
    for rel, role, fld, unit, _n in exp.values():
        df = pd.read_csv(RAW / rel)
        m, _ = service.auto_mapping(df, role)
        assert fld in m.unit_columns, f"{rel}: per-row unit column for {fld} not detected"
        res = run_pipeline(df, m, DEFAULT_STEPS[role])
        conv = [e for e in res.log if e["step"] == "normalise_units" and e["field"] == fld]
        assert conv and f"{unit!r}" in conv[0]["detail"]
        assert "m/s" not in conv[0]["detail"] and "fraction" not in conv[0]["detail"]
        raw_rows = df.drop_duplicates()
        unit_col = m.unit_columns[fld]
        assert conv[0]["n"] <= int((raw_rows[unit_col] == unit).sum())
    t = run_pipeline(pd.read_csv(RAW / "core_reference/terrain.csv"), service.auto_mapping(pd.read_csv(RAW / "core_reference/terrain.csv"), "terrain")[0], DEFAULT_STEPS["terrain"])
    assert t.df.elevation.max() < 3000 and t.df.elevation.min() > 1400


def test_run_status_update_is_atomic(tmp_path):
    """Regression: status='done' must never be visible without the report and progress=1 (race seen in the WS test)."""
    import threading

    from fireline.data.store import Store
    st = Store(tmp_path)
    rid = st.new_run("x", {})
    seen, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            r = st.get_run(rid)
            if r["status"] == "done":
                seen.append((r["progress"], r["report"] is not None))
                return

    t = threading.Thread(target=poll)
    t.start()
    st.update_run(rid, status="done", progress=1.0, stage="done", report={"ok": 1}, finished=1.0)
    t.join(5)
    stop.set()
    assert seen == [(1.0, True)]
