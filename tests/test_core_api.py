"""Core-engine API: interactive WebSocket session, Blackout checkpoint view (no truth leakage), evaluation results."""
from __future__ import annotations

import json
import struct

import numpy as np
from fastapi.testclient import TestClient

from fireline.api.app import app

client = TestClient(app)


def decode(raw: bytes) -> tuple[dict, np.ndarray]:
    n = struct.unpack("<I", raw[:4])[0]
    return json.loads(raw[4:4 + n]), np.frombuffer(raw[4 + n:], np.uint8).reshape(64, 64)


def test_meta_and_session_websocket_stream_frames_and_accept_commands():
    m = client.get("/api/core/meta").json()
    assert m["grid"]["rows"] == 64 and "S4" in m["strategies"] and "stylised" in m
    r = client.post("/api/core/sessions", json={"seed": 3, "strategy": "S1"})
    assert r.status_code == 201
    sid = r.json()["id"]
    with client.websocket_connect(f"/ws/core/{sid}") as ws:
        h0, s0 = decode(ws.receive_bytes())
        assert h0["t"] == 0 and (s0 == 1).sum() >= 1 and len(h0["units"]) == 7
        ws.send_text(json.dumps({"cmd": "step", "n": 2}))
        t = h0["t"]
        while t < 2:
            h, s = decode(ws.receive_bytes())
            t = h["t"]
        assert h["kpi"]["burned_cells"] >= h0["kpi"]["burned_cells"]
        ws.send_text(json.dumps({"cmd": "wind", "speed": 11.0, "deg": 200.0}))
        ws.send_text(json.dumps({"cmd": "unit", "id": 0, "r": 32, "c": 32}))
        ws.send_text(json.dumps({"cmd": "step", "n": 1}))        # a step guarantees a frame after both commands were applied
        h2 = h
        while h2["t"] < 3:
            h2, _ = decode(ws.receive_bytes())
        assert h2["wind"]["speed"] == 11.0 and h2["wind"]["from_deg"] == 200.0
        assert any(u["id"] == 0 and u["manual"] for u in h2["units"])
        ws.send_text(json.dumps({"cmd": "nonsense"}))


def test_session_rejects_bad_requests():
    assert client.post("/api/core/sessions", json={"strategy": "S9"}).status_code == 422
    assert client.post("/api/core/sessions", json={"fleet": {"crew": 99}}).status_code == 422
    assert client.post("/api/core/sessions", json={"fleet": {"tank": 1}}).status_code == 422
    with client.websocket_connect("/ws/core/doesnotexist") as ws:
        try:
            ws.receive_bytes()
            raise AssertionError("expected close")
        except Exception as e:  # noqa: BLE001
            assert "AssertionError" not in type(e).__name__


def test_manual_ignition_changes_the_fire():
    from fireline.ops.session import Session
    s = Session(seed=4, strategy="S0")
    n0 = int(s.sim.affected().sum())
    far = next((r, c) for r in range(60, 2, -1) for c in range(3, 60) if s.env.burnable[r, c] and not s.sim.affected()[0, r, c])
    assert s.ignite(*far) and int(s.sim.affected().sum()) == n0 + 1
    assert not s.ignite(*far)
    for _ in range(3):
        s.step()
    assert s.t == 3


def test_blackout_view_exposes_only_available_packets_and_truth_only_for_cal01():
    r = client.get("/api/blackout/BLIND01/30").json()
    assert "truth" not in r and r["sensors"]["rule"].endswith("<= 30")
    assert len(r["wind"]["speed"]) == 31
    c = client.get("/api/blackout/CAL01/30").json()
    assert "truth" in c and set(c["layers"]) == {"p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"}
    assert client.get("/api/blackout/CAL01/31").status_code == 404
    assert client.get("/api/blackout/NOPE/30").status_code == 404


def test_evaluation_endpoint_returns_saved_reports():
    e = client.get("/api/evaluation").json()
    assert e["fireline"]["n_scenarios_main"] >= 100 and e["blackout_ops"]["n_decisions"] == 100
