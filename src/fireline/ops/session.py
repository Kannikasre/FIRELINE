"""An interactive, steppable FIRELINE session on the 64x64 core engine (used by the WebSocket API).

Same fire engine, fleet executor and strategies as the evaluation; the user may add ignitions, change the wind, switch strategy
or take over single units, and every change is applied to the next step."""
from __future__ import annotations

import json
import struct
import threading
import time

import numpy as np

from blackout.prior import base_params
from fireline.agents.core_fleet import FireView, make_fleet
from fireline.agents.units import Assignment, build_units, load_types
from fireline.eval.core_episode import STEPS, edges_for, make_scenario, situation
from fireline.optim.core_planning import (
    GreedyNearest,
    NoResponse,
    PredictiveContainment,
    Strategy,
    ThreatHungarian,
)
from fireline.sim.core_env import load_core_env
from fireline.sim.engine import Simulation

STRATEGIES = {"manual": "Manual (you command every unit)", "S0": "S0 no response", "S1": "S1 greedy nearest", "S3": "S3 threat + Hungarian",
              "S4": "S4 predictive containment"}


def make_strategy(key: str) -> Strategy | None:
    return {"manual": None, "S0": NoResponse(), "S1": GreedyNearest(), "S3": ThreatHungarian(), "S4": PredictiveContainment(members=12, horizon=5)}[key]


class Session:
    def __init__(self, seed: int = 1, strategy: str = "S4", ignitions: list[list[int]] | None = None, wind: dict | None = None,
                 fleet: dict[str, int] | None = None, env=None) -> None:
        self.lock = threading.RLock()
        self.env, self.params = env or load_core_env(), base_params()
        self.edges = edges_for(self.env, self.params)
        self.types = load_types()[0]
        self.seed, self.strategy_key = seed, strategy
        self.scn = make_scenario(seed, composition=fleet, env=self.env)
        if ignitions:
            self.scn.ignitions = tuple((int(r), int(c)) for r, c in ignitions if self.env.burnable[int(r), int(c)]) or self.scn.ignitions
        if wind:
            self.scn.wind.speed[:] = float(wind.get("speed", self.scn.wind.speed[0]))
            self.scn.wind.deg[:] = float(wind.get("deg", self.scn.wind.deg[0]))
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        with self.lock:
            self.sim = Simulation(self.env, self.params, 1, seed=self.scn.seed * 10)
            self.sim.ignite(list(self.scn.ignitions))
            self.units = build_units(self.scn.composition, [self.scn.depot], self.types)
            self.fleet = make_fleet(self.env, self.units, self.scn.depot, log=False)
            self.view = FireView(self.env)
            self.strategy = make_strategy(self.strategy_key)
            if self.strategy:
                self.strategy.reset()
                if hasattr(self.strategy, "seed"):
                    self.strategy.seed = self.scn.seed
            self.manual: dict[int, Assignment] = {}
            self.t, self.peak, self.last_ms, self.log = 0, int(self.sim.burning().sum()), 0.0, []
            self._refresh()

    def _refresh(self) -> None:
        self.view.set(self.sim.burning()[0], self.sim.affected()[0], self.sim.blocked[0])

    # ------------------------------------------------------------------ commands
    def set_strategy(self, key: str) -> None:
        with self.lock:
            self.strategy_key, self.strategy = key, make_strategy(key)
            if self.strategy:
                self.strategy.reset()
                if hasattr(self.strategy, "seed"):
                    self.strategy.seed = self.scn.seed
            self.manual.clear()
            self.log.append(f"t={self.t}: strategy changed to {STRATEGIES[key]}")

    def ignite(self, r: int, c: int) -> bool:
        with self.lock:
            if not (0 <= r < 64 and 0 <= c < 64) or not self.env.burnable[r, c] or self.sim.affected()[0, r, c]:
                return False
            self.sim.arrival[:, r, c] = self.sim.t
            self.log.append(f"t={self.t}: ignition added at ({r}, {c})")
            self._refresh()
            return True

    def set_wind(self, speed: float, deg: float) -> None:
        with self.lock:
            self.scn.wind.speed[self.t:] = float(np.clip(speed, 0, 20))
            self.scn.wind.deg[self.t:] = float(deg) % 360.0
            self.log.append(f"t={self.t}: wind set to {speed:.1f} m/s from {deg % 360:.0f} deg")

    def command_unit(self, uid: int, r: int, c: int, kind: str = "attack") -> str:
        with self.lock:
            u = next((x for x in self.units if x.id == uid), None)
            if u is None or u.suspended or not (0 <= r < 64 and 0 <= c < 64):
                return "no such active unit"
            if kind == "break" and u.type.action == "break":
                ring = tuple((a, b) for a in range(max(0, r - 2), min(64, r + 3)) for b in range(max(0, c - 2), min(64, c + 3))
                             if self.view.state[a, b] == 0 and self.env.burnable[a, b])
                self.manual[uid] = Assignment(uid, "break", (r, c), ring, "ordered by you: firebreak")
            elif u.type.action == "attack":
                self.manual[uid] = Assignment(uid, "attack", (r, c), reason="ordered by you")
            else:
                self.manual[uid] = Assignment(uid, "break", (r, c), tuple((r, c) for _ in [0]), "ordered by you: firebreak")
            self.log.append(f"t={self.t}: you sent {u.type.name} {uid} to ({r}, {c})")
            return "ok"

    def release_unit(self, uid: int) -> None:
        with self.lock:
            self.manual.pop(uid, None)

    # ------------------------------------------------------------------ stepping
    @property
    def done(self) -> bool:
        return not bool(self.sim.burning().any()) or self.t >= STEPS * 2

    def step(self) -> None:
        with self.lock:
            if self.done:
                return
            self._refresh()
            t0 = time.perf_counter()
            plan: dict[int, Assignment] = {}
            self.fleet.prepare(self.view)
            if self.strategy is not None and self.strategy_key != "S0":
                sit = situation(self.sim, self.scn, self.params, self.edges, self.t, self.scn.seed)
                plan = dict(self.strategy.plan(sit, self.fleet, self.view))
            plan.update(self.manual)
            self.fleet.assign(plan, self.view)
            self.last_ms = 1000 * (time.perf_counter() - t0)
            self.fleet.step(self.view)
            m = self.view.take()
            if m.any():
                self.sim.treat(m)
            self.sim.step(*self.scn.wind.at(self.t))
            self.t += 1
            self._refresh()
            lost = self.fleet.violations
            self.fleet.check_safety(self.view)
            if self.fleet.violations > lost:
                self.log.append(f"t={self.t}: a unit was lost to the fire")
            self.peak = max(self.peak, int(self.sim.burning().sum()))

    # ------------------------------------------------------------------ frames
    def meta_json(self) -> dict:
        sp, dg, _ = self.scn.wind.at(self.t)
        aff = self.sim.affected()[0]
        return {
            "t": self.t, "minutes": self.t * 10, "done": self.done, "strategy": self.strategy_key, "decision_ms": round(self.last_ms, 1),
            "wind": {"speed": sp, "from_deg": dg}, "scenario": self.scn.name, "seed": self.seed, "depot": list(self.scn.depot),
            "kpi": {"burned_cells": int(aff.sum()), "burned_ha": float(aff.sum()), "active": int(self.sim.burning().sum()), "peak_active": self.peak,
                    "value_burned": float((self.scn.value * aff).sum()), "units_lost": self.fleet.violations, "water": self.fleet.water_used(),
                    "travel_m": self.fleet.travel_m(), "actions": self.fleet.actions(), "contained": bool(self.t > 0 and not self.sim.burning().any())},
            "units": [{"id": u.id, "type": u.type.name, "r": u.pos[0], "c": u.pos[1], "status": u.status, "tank": u.tank, "tank_max": u.type.tank,
                       "lost": u.suspended, "manual": u.id in self.manual,
                       "target": list(u.assignment.cell) if u.assignment and u.assignment.cell else None,
                       "kind": u.assignment.kind if u.assignment else None, "reason": u.assignment.reason if u.assignment else "",
                       "eta": round(u.assignment.eta_steps, 1) if u.assignment else 0.0} for u in self.units],
            "log": self.log[-8:],
        }

    def frame(self) -> bytes:
        """[4-byte length][JSON][4096 bytes: 0 unburnt, 1 burning, 2 burnt-out, 3 treated, 4 rock]"""
        with self.lock:
            head = json.dumps(self.meta_json()).encode()
            return struct.pack("<I", len(head)) + head + self.view.state.astype(np.uint8).tobytes()
