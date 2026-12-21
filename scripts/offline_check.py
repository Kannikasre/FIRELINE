"""Offline check: run a full episode and the API app with all network access blocked.

Passes only if nothing tries to open a socket to a non-loopback address.
"""
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

attempts: list[str] = []
_real_connect = socket.socket.connect


def _guard(self, address):
    host = address[0] if isinstance(address, tuple) else str(address)
    if host not in ("127.0.0.1", "::1", "localhost"):
        attempts.append(str(address))
        raise OSError(f"network blocked by offline_check: {address}")
    return _real_connect(self, address)


def _no_dns(*a, **k):
    attempts.append(f"dns:{a[:1]}")
    raise OSError("dns blocked by offline_check")


socket.socket.connect = _guard  # type: ignore[assignment]
socket.getaddrinfo = _no_dns  # type: ignore[assignment]

from fireline.eval.episode import make_synthetic_scenario, run_episode  # noqa: E402
from fireline.eval.suite import make_strategy  # noqa: E402

sc = make_synthetic_scenario(seed=17, max_steps=48)
strat, risk = make_strategy("S4p", 17)
k = run_episode(sc, strat, seed=17, risk=risk)
from fastapi.testclient import TestClient  # noqa: E402
from fireline.api.app import app  # noqa: E402

c = TestClient(app)
assert c.get("/api/meta").status_code == 200
assert c.post("/api/scenario", json={"seed": 3}).status_code == 200
if attempts:
    print("FAIL: network attempts:", attempts)
    sys.exit(1)
print("offline-check OK: episode and API ran with network blocked; burned_ha =", {kk: v for kk, v in k.items() if "burn" in kk})
