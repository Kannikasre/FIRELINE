"""Intervention strategies S0-S4. Each maps (simulation, fleet, context) to unit assignments."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.optimize import linear_sum_assignment

from fireline.agents.fleet import Cell, Fleet
from fireline.agents.units import Assignment, Unit
from fireline.optim.risk import RiskModel, UniformRisk
from fireline.sim.ca import BURNING, UNBURNT, Simulation, _shift_add
from fireline.sim.spread import OFFSETS

BIG = 1e6


@dataclass
class Context:
    value: np.ndarray
    risk: RiskModel = field(default_factory=UniformRisk)
    weights: dict[str, float] = field(default_factory=dict)
    seed: int = 0


def _shift(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = arr[r + dr, c + dc], zero outside the grid."""
    out = np.zeros_like(arr)
    h, w = arr.shape
    rs, re, cs, ce = max(0, -dr), min(h, h - dr), max(0, -dc), min(w, w - dc)
    out[rs:re, cs:ce] = arr[rs + dr : re + dr, cs + dc : ce + dc]
    return out


@dataclass
class Group:
    id: int
    cells: list[Cell]  # front cells, strongest first
    threat: float
    contrib: dict[Cell, float]


def analyse(sim: Simulation, rv: np.ndarray) -> tuple[list[Group], np.ndarray, np.ndarray]:
    """Front groups ranked by threat, the per-cell contribution map and the hazard map."""
    rates = sim.spread_rates()
    x = sim.source_hazard(rates)
    open_rv = np.where(sim.state == UNBURNT, rv, 0.0)
    contrib = np.zeros(sim.state.shape)
    for k, (dr, dc) in enumerate(OFFSETS):
        contrib += x[k] * _shift(open_rv, dr, dc)
    hazard = np.zeros(sim.state.shape)
    for k, (dr, dc) in enumerate(OFFSETS):
        _shift_add(hazard, x[k], dr, dc)
    front = contrib > 0
    labels, n = label(binary_dilation(front, iterations=2))
    groups: list[Group] = []
    for g in range(1, n + 1):
        cells = [tuple(int(v) for v in rc) for rc in np.argwhere(front & (labels == g))]
        if not cells:
            continue
        cells.sort(key=lambda c: -contrib[c])
        groups.append(Group(g, cells, float(sum(contrib[c] for c in cells)), {c: float(contrib[c]) for c in cells}))
    groups.sort(key=lambda g: -g.threat)
    return groups, contrib, hazard


class Strategy:
    name = "base"
    uses_fleet = True

    def reset(self) -> None:  # called once per episode
        return None

    def plan(self, sim: Simulation, fleet: Fleet, ctx: Context, t: int) -> dict[int, Assignment]:
        raise NotImplementedError


class NoResponse(Strategy):
    name = "S0_no_response"
    uses_fleet = False

    def plan(self, sim, fleet, ctx, t):  # type: ignore[no-untyped-def]
        return {}


def _collar(sim: Simulation, target: Cell, radius: int = 2) -> tuple[Cell, ...]:
    h, w = sim.state.shape
    cells = [
        (r, c)
        for r in range(max(0, target[0] - radius), min(h, target[0] + radius + 1))
        for c in range(max(0, target[1] - radius), min(w, target[1] + radius + 1))
        if sim.state[r, c] == UNBURNT
    ]
    cells.sort(key=lambda x: (x[0] - target[0]) ** 2 + (x[1] - target[1]) ** 2)
    return tuple(cells)


class GreedyNearest(Strategy):
    """Baseline: every unit independently heads for the nearest burning cell."""

    name = "S1_greedy_nearest"

    def __init__(self, breaks: bool = True) -> None:
        self.breaks = breaks

    def plan(self, sim, fleet, ctx, t):  # type: ignore[no-untyped-def]
        burning = [tuple(int(v) for v in rc) for rc in np.argwhere(sim.state == BURNING)]
        out: dict[int, Assignment] = {}
        if not burning:
            return out
        arr = np.array(burning)
        for u in fleet.alive():
            d = (arr[:, 0] - u.pos[0]) ** 2 + (arr[:, 1] - u.pos[1]) ** 2
            tgt = burning[int(np.argmin(d))]
            reason = f"nearest burning cell {tgt}, {math.sqrt(float(d.min())):.1f} cells away"
            if u.type.action == "break":
                if self.breaks:
                    out[u.id] = Assignment(u.id, "break", tgt, _collar(sim, tgt), reason)
            else:
                out[u.id] = Assignment(u.id, "attack", tgt, reason=reason)
        return out


class StaticRandom(Strategy):
    """Sanity baseline: each unit moves once to a random cell and then holds."""

    name = "S2_static_random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._spots: dict[int, Cell] = {}

    def reset(self) -> None:
        self._spots = {}

    def plan(self, sim, fleet, ctx, t):  # type: ignore[no-untyped-def]
        if not self._spots:
            rng = np.random.default_rng(self.seed)
            cand = np.argwhere(sim.env.fuel > 0)
            for u in fleet.alive():
                self._spots[u.id] = tuple(int(v) for v in cand[rng.integers(len(cand))])
        return {
            u.id: Assignment(u.id, "attack", self._spots[u.id], reason="random static position")
            for u in fleet.alive()
        }


def _chain(cells: list[Cell], start: Cell) -> list[Cell]:
    """Order cells as a nearest-neighbour chain beginning closest to `start`."""
    left, out, cur = list(cells), [], start
    while left:
        nxt = min(left, key=lambda c: (c[0] - cur[0]) ** 2 + (c[1] - cur[1]) ** 2)
        left.remove(nxt)
        out.append(nxt)
        cur = nxt
    return out


class ThreatHungarian(Strategy):
    """S3: score front hotspots by expected value at risk and match units optimally."""

    def __init__(self, threat_weight: float = 6.0, name: str = "S3_threat_hungarian",
                 focus_top: bool = False, breaks: bool = True) -> None:
        self.name = name
        self.breaks = breaks
        self.w = threat_weight
        self.focus_top = focus_top

    def plan(self, sim, fleet, ctx, t):  # type: ignore[no-untyped-def]
        prob = ctx.risk.predict(sim.env, sim, t)
        rv = ctx.value * np.maximum(prob, 0.02)
        groups, contrib, hazard = analyse(sim, rv)
        out: dict[int, Assignment] = {}
        if not groups:
            return out
        if self.focus_top:
            groups = groups[:1]
        total = sum(g.threat for g in groups)
        units = fleet.alive()

        slots: list[tuple[Group, Cell]] = []
        for g in groups:
            for c in g.cells[: min(3, math.ceil(len(g.cells) / 5))]:
                slots.append((g, c))
        top = max(g.contrib[c] for g, c in slots)
        attackers = [u for u in units if u.type.action == "attack" and u.refill_left == 0
                     and not (u.type.tank and u.tank < u.type.water_per_cell)]
        if attackers and slots:
            cost = np.full((len(attackers), len(slots)), BIG)
            for i, u in enumerate(attackers):
                wait = max(u.cooldown_left, 0)
                for j, (g, c) in enumerate(slots):
                    eta = fleet.eta_steps(u, c)
                    if math.isfinite(eta):
                        cost[i, j] = eta + wait - self.w * g.contrib[c] / top
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= BIG:
                    continue
                u, (g, c) = attackers[i], slots[j]
                alt = np.argsort(cost[i])[:3]
                alts = tuple(
                    f"hotspot {slots[a][1]} (group {slots[a][0].id}) score {cost[i, a]:.1f}"
                    for a in alt if a != j and cost[i, a] < BIG
                )[:2]
                out[u.id] = Assignment(
                    u.id, "attack", c,
                    reason=(f"front group {g.id} ({len(g.cells)} cells) holds {g.threat / total:.0%} of "
                            f"total threat; this cell carries {g.contrib[c] / g.threat:.0%} of the group"),
                    eta_steps=fleet.eta_steps(u, c), alternatives=alts,
                )

        dozers = [u for u in units if u.type.action == "break"] if self.breaks else []
        if dozers:
            blur = gaussian_filter(hazard * rv, sigma=2.0)
            near_fire = binary_dilation(sim.state == BURNING, iterations=1)
            sites: list[tuple[Group, list[Cell]]] = []
            for g in groups[:3]:
                gm = np.zeros(sim.state.shape, dtype=bool)
                for c in g.cells:
                    gm[c] = True
                ring = binary_dilation(gm, iterations=4) & (sim.state == UNBURNT) & ~near_fire
                cand = [tuple(int(v) for v in rc) for rc in np.argwhere(ring)]
                cand.sort(key=lambda c: -blur[c])
                chosen = cand[:12]
                if chosen:
                    sites.append((g, chosen))
            if sites:
                cost = np.full((len(dozers), len(sites)), BIG)
                ordered: list[list[Cell]] = []
                for j, (g, chosen) in enumerate(sites):
                    ordered.append(chosen)
                for i, u in enumerate(dozers):
                    for j, (g, chosen) in enumerate(sites):
                        line = _chain(chosen, u.pos)
                        eta = fleet.eta_steps(u, line[0])
                        if math.isfinite(eta):
                            cost[i, j] = eta - self.w * g.threat / groups[0].threat
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    if cost[i, j] >= BIG:
                        continue
                    u, (g, chosen) = dozers[i], sites[j]
                    line = _chain(chosen, u.pos)
                    out[u.id] = Assignment(
                        u.id, "break", line[0], tuple(line),
                        reason=f"firebreak ahead of front group {g.id} (threat {g.threat / total:.0%}); "
                               f"{len(line)} highest-hazard cells 2-4 cells from the flames",
                        eta_steps=fleet.eta_steps(u, line[0]),
                    )
        return out


class PredictiveContainment(Strategy):
    """S4: rolling-horizon model-predictive control over candidate plans.

    Each candidate plan is rolled forward K times over the horizon with the real fleet
    model and the same random seeds for every candidate; the plan with the lowest expected
    cost is executed for one step, then everything is replanned.
    """

    name = "S4_predictive_mpc"

    def __init__(self, horizon: int = 6, rollouts: int = 6, weights: dict[str, float] | None = None,
                 breaks: bool = True) -> None:
        self.h, self.k = horizon, rollouts
        self.w = weights or {}
        self.candidates: list[Strategy] = [
            ThreatHungarian(6.0, "balanced", breaks=breaks),
            ThreatHungarian(0.0, "nearest-first", breaks=breaks),
            ThreatHungarian(15.0, "threat-first", breaks=breaks),
            ThreatHungarian(6.0, "focus-top-front", focus_top=True, breaks=breaks),
            GreedyNearest(breaks=breaks),
        ]
        self.last_scores: dict[str, float] = {}

    def _cost(self, sim: Simulation, fleet: Fleet, f0: tuple[float, int, int], value: np.ndarray) -> float:
        w = self.w
        cell = sim.env.cell_size_m
        burned = float(value[sim.ignition_time >= 0].sum())
        return (
            w.get("burned_value", 1.0) * burned
            + w.get("active_cell", 3.0) * sim.active_cells()
            + w.get("water", 0.05) * (fleet.water_used() - f0[1])
            + w.get("travel", 0.02) * (fleet.travel_m() - f0[0]) / cell
            + w.get("safety_violation", 50.0) * (fleet.violations - f0[2])
        )

    def _evaluate(self, plan: dict[int, Assignment], sim: Simulation, fleet: Fleet, ctx: Context,
                  t: int, f0: tuple[float, int, int], rollouts: int) -> float:
        total = 0.0
        for k in range(rollouts):
            s = sim.clone(ctx.seed * 100003 + t * 131 + k)
            f = fleet.clone()
            f.assign(plan, s)
            for _ in range(self.h):
                f.step(s)
                s.step()
                f.check_safety(s)
            total += self._cost(s, f, f0, ctx.value)
        return total / rollouts

    def plan(self, sim, fleet, ctx, t):  # type: ignore[no-untyped-def]
        if sim.contained():
            return {}
        self.w = ctx.weights or self.w
        plans = [c.plan(sim, fleet, ctx, t) for c in self.candidates]
        names = [c.name for c in self.candidates]
        f0 = (fleet.travel_m(), fleet.water_used(), fleet.violations)
        scores = [self._evaluate(p, sim, fleet, ctx, t, f0, self.k) for p in plans]
        best = int(np.argmin(scores))
        self.last_scores = dict(zip(names, scores))
        chosen, chosen_score, label_ = dict(plans[best]), scores[best], names[best]

        # local search: send one attacker to the top hotspot of a different front group
        prob = ctx.risk.predict(sim.env, sim, t)
        groups, _, _ = analyse(sim, ctx.value * np.maximum(prob, 0.02))
        moved = 0
        for uid in sorted(chosen):
            a = chosen[uid]
            if a.kind != "attack" or a.cell is None:
                continue
            used = {x.cell for x in chosen.values() if x.cell is not None}
            alts = [g.cells[0] for g in groups[:3] if g.cells[0] not in used][:2]
            for cell in alts:
                trial = dict(chosen)
                trial[uid] = Assignment(uid, "attack", cell, reason="retargeted by lookahead")
                sc = self._evaluate(trial, sim, fleet, ctx, t, f0, max(3, self.k // 2))
                base = self._evaluate(chosen, sim, fleet, ctx, t, f0, max(3, self.k // 2))
                if sc < base - 0.5:
                    chosen, chosen_score, moved = trial, sc, moved + 1
                    break
        self.last_scores["local_search_moves"] = float(moved)
        rejected = tuple(
            f"plan '{names[i]}' rejected: expected cost {scores[i]:.1f} vs {scores[best]:.1f}"
            for i in np.argsort(scores)[1:3]
        )
        return {
            uid: Assignment(
                uid, a.kind, a.cell, a.cells,
                a.reason if a.reason == "retargeted by lookahead" else
                f"[MPC plan '{label_}', expected cost {chosen_score:.1f} over {self.h} steps] {a.reason}",
                a.eta_steps, rejected + a.alternatives,
            )
            for uid, a in chosen.items()
        }
