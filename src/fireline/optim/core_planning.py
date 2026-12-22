"""Strategies for the 64x64 core engine. All of them see the same `Situation` and return unit assignments.

S0 no response | S1 greedy nearest fire | S3 threat-ranked hotspots + Hungarian assignment (no lookahead)
S4 predictive containment: rolling-horizon planning on a forecast ensemble, replanned every step.

The same S3/S4 code runs in FIRELINE mode (the fire state is known exactly: probabilities are 0 or 1) and in BLACKOUT mode
(probabilities come from the state estimator), so the only difference between the two is what the planner is told.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.optimize import linear_sum_assignment

from fireline.agents.core_fleet import FireView
from fireline.agents.fleet import Cell, Fleet
from fireline.agents.units import Assignment
from fireline.sim.ca import BURNING, UNBURNT
from fireline.sim.core_env import Env
from fireline.sim.engine import DIRS, EdgeCache, SimParams, Simulation

BIG = 1e6
BURN_AGO, OUT_AGO = 2, 12            # assumed age of a burning cell / of an extinguished cell when only the state is known


class CachedEdges(EdgeCache):
    """EdgeCache that remembers every wind it has seen, so forecast groups with different winds do not thrash it."""

    def __init__(self, env: Env, params: SimParams) -> None:
        super().__init__(env, params)
        self._memo: dict[tuple, np.ndarray] = {}

    def get(self, speed: float, deg: float, md: float) -> np.ndarray:
        key = (round(speed, 1), round(deg), round(md, 3))
        if key not in self._memo:
            if len(self._memo) > 64:
                self._memo.clear()
            self._memo[key] = super().get(speed, deg, md)
        return self._memo[key]


@dataclass
class Situation:
    """What the planner is told at step t. Probabilities are exactly 0/1 when the fire state is known."""
    env: Env
    t: int
    wind: tuple[float, float]                 # (speed m/s, bearing wind blows FROM) now
    p_burning: np.ndarray
    p_affected: np.ndarray
    blocked: np.ndarray                        # treated cells
    value: np.ndarray
    params: SimParams
    edges: CachedEdges
    seed: int = 0
    unit_buffer_p: float = 0.10                # units keep away from cells that burn with at least this probability
    horizon: int = 6

    @property
    def burning(self) -> np.ndarray:           # conservative: used for unit safety and for what an attacker may hit
        return self.p_burning >= self.unit_buffer_p

    @property
    def open_value(self) -> np.ndarray:
        return np.where(self.env.burnable & ~self.blocked, self.value * (1.0 - self.p_affected), 0.0)

    def view(self) -> FireView:
        v = FireView(self.env)
        v.set(self.burning, self.p_affected >= 0.5, self.blocked)
        return v


def src_view(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = arr[r + dr, c + dc], zero outside the grid."""
    out = np.zeros_like(arr)
    R, C = arr.shape
    out[max(0, -dr):R - max(0, dr), max(0, -dc):C - max(0, dc)] = arr[max(0, dr):R - max(0, -dr), max(0, dc):C - max(0, -dc)]
    return out


def threat_maps(sit: Situation) -> tuple[np.ndarray, np.ndarray]:
    """contrib[s]: expected value that burning cell s endangers next step; hazard[t]: chance cell t ignites next step."""
    P = sit.edges.get(sit.wind[0], sit.wind[1], 0.0)
    ov = sit.open_value
    w = sit.p_burning
    contrib = np.zeros(ov.shape)
    fail = np.ones(ov.shape)
    for k, (dr, dc) in enumerate(DIRS):
        contrib += src_view(P[k] * ov, dr, dc)
        fail *= 1.0 - P[k] * src_view(w, -dr, -dc)
    return contrib * w, 1.0 - fail


@dataclass
class Group:
    id: int
    cells: list[Cell]
    threat: float
    contrib: dict[Cell, float]


def front_groups(sit: Situation) -> tuple[list[Group], np.ndarray, np.ndarray]:
    contrib, hazard = threat_maps(sit)
    front = contrib > 1e-9
    labels, n = label(binary_dilation(front, iterations=2))
    groups: list[Group] = []
    for g in range(1, n + 1):
        cells = [(int(r), int(c)) for r, c in np.argwhere(front & (labels == g))]
        if cells:
            cells.sort(key=lambda c: -contrib[c])
            groups.append(Group(g, cells, float(sum(contrib[c] for c in cells)), {c: float(contrib[c]) for c in cells}))
    groups.sort(key=lambda g: -g.threat)
    return groups, contrib, hazard


class Strategy:
    name = "base"
    uses_fleet = True

    def reset(self) -> None:
        return None

    def plan(self, sit: Situation, fleet: Fleet, view: FireView) -> dict[int, Assignment]:
        raise NotImplementedError


class NoResponse(Strategy):
    name = "S0 no response"
    uses_fleet = False

    def plan(self, sit, fleet, view):  # type: ignore[no-untyped-def]
        return {}


def _collar(view: FireView, target: Cell, radius: int = 2) -> tuple[Cell, ...]:
    h, w = view.state.shape
    cells = [(r, c) for r in range(max(0, target[0] - radius), min(h, target[0] + radius + 1))
             for c in range(max(0, target[1] - radius), min(w, target[1] + radius + 1)) if view.state[r, c] == UNBURNT]
    cells.sort(key=lambda x: (x[0] - target[0]) ** 2 + (x[1] - target[1]) ** 2)
    return tuple(cells)


class GreedyNearest(Strategy):
    """Baseline: every unit independently heads for the nearest believed-burning cell."""
    name = "S1 greedy nearest"

    def __init__(self, breaks: bool = True) -> None:
        self.breaks = breaks

    def plan(self, sit, fleet, view):  # type: ignore[no-untyped-def]
        burning = [(int(r), int(c)) for r, c in np.argwhere(view.state == BURNING)]
        out: dict[int, Assignment] = {}
        if not burning:
            return out
        arr = np.array(burning)
        for u in fleet.alive():
            d = (arr[:, 0] - u.pos[0]) ** 2 + (arr[:, 1] - u.pos[1]) ** 2
            tgt = burning[int(np.argmin(d))]
            why = f"nearest burning cell {tgt}, {math.sqrt(float(d.min())):.1f} cells away"
            if u.type.action == "break":
                if self.breaks:
                    out[u.id] = Assignment(u.id, "break", tgt, _collar(view, tgt), why)
            else:
                out[u.id] = Assignment(u.id, "attack", tgt, reason=why)
        return out


def _chain(cells: list[Cell], start: Cell) -> list[Cell]:
    left, out, cur = list(cells), [], start
    while left:
        nxt = min(left, key=lambda c: (c[0] - cur[0]) ** 2 + (c[1] - cur[1]) ** 2)
        left.remove(nxt)
        out.append(nxt)
        cur = nxt
    return out


class ThreatHungarian(Strategy):
    """S3: rank front hotspots by the value they endanger and match units to them optimally (Hungarian)."""

    def __init__(self, threat_weight: float = 6.0, name: str = "S3 threat + Hungarian", focus_top: bool = False, breaks: bool = True) -> None:
        self.name, self.w, self.focus_top, self.breaks = name, threat_weight, focus_top, breaks

    def plan(self, sit, fleet, view):  # type: ignore[no-untyped-def]
        groups, _contrib, hazard = front_groups(sit)
        out: dict[int, Assignment] = {}
        if not groups:
            return out
        if self.focus_top:
            groups = groups[:1]
        total = sum(g.threat for g in groups)
        units = fleet.alive()
        slots = [(g, c) for g in groups for c in g.cells[: min(3, math.ceil(len(g.cells) / 5))]]
        top = max(g.contrib[c] for g, c in slots)
        attackers = [u for u in units if u.type.action == "attack" and u.refill_left == 0 and not (u.type.tank and u.tank < u.type.water_per_cell)]
        if attackers and slots:
            cost = np.full((len(attackers), len(slots)), BIG)
            for i, u in enumerate(attackers):
                wait = max(u.cooldown_left, 0)
                for j, (g, c) in enumerate(slots):
                    eta = fleet.eta_steps(u, c)
                    if math.isfinite(eta):
                        cost[i, j] = eta + wait - self.w * g.contrib[c] / top
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] >= BIG:
                    continue
                u, (g, c) = attackers[i], slots[j]
                out[u.id] = Assignment(u.id, "attack", c, reason=f"front group {g.id} ({len(g.cells)} cells) holds {g.threat / total:.0%} of the threat",
                                       eta_steps=fleet.eta_steps(u, c))
        dozers = [u for u in units if u.type.action == "break"] if self.breaks else []
        if dozers:
            blur = gaussian_filter(hazard * sit.value, sigma=2.0)
            near_fire = binary_dilation(view.state == BURNING, iterations=1)
            sites: list[tuple[Group, list[Cell]]] = []
            for g in groups[:3]:
                gm = np.zeros(view.state.shape, dtype=bool)
                for c in g.cells:
                    gm[c] = True
                ring = binary_dilation(gm, iterations=4) & (view.state == UNBURNT) & ~near_fire & sit.env.burnable
                cand = sorted(((int(r), int(c)) for r, c in np.argwhere(ring)), key=lambda c: -blur[c])[:12]
                if cand:
                    sites.append((g, cand))
            if sites:
                cost = np.full((len(dozers), len(sites)), BIG)
                for i, u in enumerate(dozers):
                    for j, (g, chosen) in enumerate(sites):
                        eta = fleet.eta_steps(u, _chain(chosen, u.pos)[0])
                        if math.isfinite(eta):
                            cost[i, j] = eta - self.w * g.threat / groups[0].threat
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols, strict=True):
                    if cost[i, j] >= BIG:
                        continue
                    u, (g, chosen) = dozers[i], sites[j]
                    line = _chain(chosen, u.pos)
                    out[u.id] = Assignment(u.id, "break", line[0], tuple(line), reason=f"firebreak ahead of front group {g.id}",
                                           eta_steps=fleet.eta_steps(u, line[0]))
        return out


# ------------------------------------------------------------------------------------------- forecast ensemble
@dataclass
class Forecast:
    """K fires started from states sampled from the planner's beliefs, stepped under assumed winds. Groups share a wind scenario."""
    sims: list[Simulation]
    winds: list[list[tuple[float, float]]]      # per group, wind for each future step
    t0: int
    base_affected: np.ndarray                   # (R, C) believed affected at t0 (for 'new' counting)
    k: int = 0                                  # steps taken

    def treat(self, mask: np.ndarray) -> None:
        for s in self.sims:
            s.treat(mask)

    def step(self) -> None:
        for s, w in zip(self.sims, self.winds, strict=True):
            sp, dg = w[min(self.k, len(w) - 1)]
            s.step(sp, dg, 0.0)
        self.k += 1

    def consensus(self) -> tuple[np.ndarray, np.ndarray]:
        b = np.concatenate([s.burning() for s in self.sims]).mean(0) >= 0.5
        a = np.concatenate([s.affected() for s in self.sims]).mean(0) >= 0.5
        return b, a

    def expected_new_value(self, value: np.ndarray) -> float:
        new = np.concatenate([s.affected() for s in self.sims]) & ~self.base_affected[None]
        return float((new * value[None]).sum((1, 2)).mean())

    def expected_active(self) -> float:
        return float(np.concatenate([s.burning() for s in self.sims]).sum((1, 2)).mean())


def build_forecast(sit: Situation, members: int, hedge: bool, seed: int, steps: int | None = None) -> Forecast:
    steps = steps or sit.horizon
    spd, deg = sit.wind
    rng = np.random.default_rng([seed, sit.t, 5])
    if hedge and members >= 12:
        n_s = max(2, members // 10)
        plan = [(members - 2 * n_s, 0.0, 0), (n_s, 130.0, 2), (n_s, -130.0, 2)]
    else:
        plan = [(members, 0.0, 0)]
    sims, winds = [], []
    for gi, (m, shift, at) in enumerate(plan):
        sim = Simulation(sit.env, sit.params, m, seed=seed * 7919 + sit.t * 31 + gi)
        sim.edges = sit.edges
        sim.t = sit.t
        u = rng.random((m,) + sit.env.shape)                      # one draw per cell: burning implies affected (monotone coupling)
        bur = u < sit.p_burning[None]
        aff = u < np.maximum(sit.p_affected, sit.p_burning)[None]
        sim.arrival[:] = -1
        sim.arrival[aff] = max(sit.t - OUT_AGO, 0)
        sim.arrival[bur] = max(sit.t - BURN_AGO, 0)
        sim.out[:] = aff & ~bur
        sim.blocked[:] = sit.blocked[None]
        sims.append(sim)
        winds.append([(spd, deg) if h < at else (spd, (deg + shift) % 360.0) for h in range(steps)])
    return Forecast(sims, winds, sit.t, sit.p_affected >= 0.5)


class PredictiveContainment(Strategy):
    """S4: score several candidate plans by simulating the fleet and a forecast ensemble forward, execute the best, replan next step."""

    def __init__(self, horizon: int = 6, members: int = 20, hedge: bool = True, breaks: bool = True, local_search: bool = True,
                 weights: dict[str, float] | None = None, name: str = "S4 predictive containment") -> None:
        self.name, self.h, self.k, self.hedge, self.local = name, horizon, members, hedge, local_search
        self.w = weights or {}
        self.cands: list[Strategy] = [
            ThreatHungarian(6.0, "balanced", breaks=breaks), ThreatHungarian(0.0, "nearest-first", breaks=breaks),
            ThreatHungarian(15.0, "threat-first", breaks=breaks), ThreatHungarian(6.0, "focus-top-front", focus_top=True, breaks=breaks),
            GreedyNearest(breaks=breaks)]
        self.last_scores: dict[str, float] = {}
        self.seed = 0

    def reset(self) -> None:
        self.last_scores = {}

    def _score(self, plan: dict[int, Assignment], sit: Situation, fleet: Fleet, f0: tuple[float, int, int], fc_seed: int) -> float:
        fc = build_forecast(sit, self.k, self.hedge, fc_seed, self.h)          # same seed for every candidate: common random numbers
        fl = fleet.clone()
        v = FireView(sit.env)
        blocked = sit.blocked.copy()

        def sync() -> None:
            b, a = fc.consensus()
            v.set(b, a, fc.sims[0].blocked[0])

        fl.assign(plan, sit.view())
        for _ in range(self.h):
            sync()
            fl.step(v)
            fc.treat(v.take())
            fc.step()
            sync()
            fl.check_safety(v)
        del blocked
        w = self.w
        cell = sit.env.cell_m
        return (w.get("burned_value", 1.0) * fc.expected_new_value(sit.value) + w.get("active_cell", 3.0) * fc.expected_active()
                + w.get("water", 0.05) * (fl.water_used() - f0[1]) + w.get("travel", 0.02) * (fl.travel_m() - f0[0]) / cell
                + w.get("safety_violation", 50.0) * (fl.violations - f0[2]))

    def plan(self, sit, fleet, view):  # type: ignore[no-untyped-def]
        if not (sit.p_burning >= 0.05).any():
            return {}
        plans = [c.plan(sit, fleet, view) for c in self.cands]
        names = [c.name for c in self.cands]
        f0 = (fleet.travel_m(), fleet.water_used(), fleet.violations)
        seed = self.seed * 100003 + sit.t * 131
        scores = [self._score(p, sit, fleet, f0, seed) for p in plans]
        best = int(np.argmin(scores))
        self.last_scores = dict(zip(names, scores, strict=True))
        chosen, chosen_score, label_ = dict(plans[best]), scores[best], names[best]
        moved = 0
        if self.local:
            groups, _, _ = front_groups(sit)
            for uid in sorted(chosen):
                a = chosen[uid]
                if a.kind != "attack" or a.cell is None:
                    continue
                used = {x.cell for x in chosen.values() if x.cell is not None}
                for cell in [g.cells[0] for g in groups[:3] if g.cells[0] not in used][:2]:
                    trial = dict(chosen)
                    trial[uid] = Assignment(uid, "attack", cell, reason="retargeted by lookahead")
                    sc = self._score(trial, sit, fleet, f0, seed)
                    if sc < chosen_score - 0.5:
                        chosen, chosen_score, moved = trial, sc, moved + 1
                        break
        self.last_scores["local_search_moves"] = float(moved)
        return {uid: Assignment(uid, a.kind, a.cell, a.cells, a.reason if a.reason == "retargeted by lookahead"
                                else f"[plan '{label_}', expected cost {chosen_score:.1f} over {self.h} steps] {a.reason}", a.eta_steps)
                for uid, a in chosen.items()}
