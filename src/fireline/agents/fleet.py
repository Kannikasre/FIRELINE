"""Fleet executor: terrain-dependent movement, capacity, cooldown, refill and safety rules."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from fireline.agents.units import Assignment, Unit, UnitType
from fireline.sim.ca import BURNING, UNBURNT, Simulation
from fireline.sim.environment import Environment
from fireline.sim.spread import OFFSETS

Cell = tuple[int, int]


class _Graph:
    """Static movement graph of one unit type over the terrain."""

    def __init__(self, env: Environment, t: UnitType) -> None:
        h, w = env.shape
        idx = np.arange(h * w).reshape(h, w)
        src, dst, cost = [], [], []
        for dr, dc in OFFSETS:
            r0, r1 = max(0, -dr), min(h, h - dr)
            c0, c1 = max(0, -dc), min(w, w - dc)
            a = idx[r0:r1, c0:c1]
            b = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            length = env.cell_size_m * float(np.hypot(dr, dc))
            tan = np.abs(env.elevation[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                         - env.elevation[r0:r1, c0:c1]) / length
            ok = np.ones_like(tan, dtype=bool)
            if t.kind != "air":
                ok &= tan <= t.max_slope_tan
                ok &= env.fuel[r0 + dr : r1 + dr, c0 + dc : c1 + dc] != 0
            mult = 1.0 if t.kind == "air" else 1.0 + 2.0 * tan
            c = np.full(tan.shape, np.hypot(dr, dc)) * mult
            src.append(a[ok]); dst.append(b[ok]); cost.append(c[ok])
        self.src = np.concatenate(src)
        self.dst = np.concatenate(dst)
        self.cost = np.concatenate(cost)
        self.n = h * w
        self.w = w


class Fleet:
    def __init__(self, env: Environment, units: list[Unit], depot: Cell, log: bool = True) -> None:
        self.env = env
        self.units = units
        self.depot = depot
        self.log = log
        self.events: list[dict] = []
        self.violations = 0
        self.step_count = 0
        self._graphs: dict[str, _Graph] = {}
        for u in units:
            if u.type.name not in self._graphs:
                self._graphs[u.type.name] = _Graph(env, u.type)
        self._dist: dict[int, np.ndarray] = {}
        self._pred: dict[int, np.ndarray] = {}

    # ---------------------------------------------------------------- copying
    def clone(self) -> Fleet:
        c = object.__new__(Fleet)
        c.__dict__.update(self.__dict__)
        c.units = [copy.copy(u) for u in self.units]
        for u in c.units:
            u.path = list(u.path)
        c.log = False
        c.events = []
        c._dist, c._pred = self._dist, self._pred
        return c

    # ---------------------------------------------------------------- planning
    def alive(self) -> list[Unit]:
        return [u for u in self.units if not u.suspended]

    def _forbidden(self, sim: Simulation, buffer: int) -> np.ndarray:
        burning = sim.state == BURNING
        return binary_dilation(burning, iterations=buffer) if buffer > 0 else burning

    def prepare(self, sim: Simulation) -> None:
        """Compute travel costs from every unit to every cell under the current fire."""
        self._dist, self._pred = {}, {}
        w = self.env.shape[1]
        for name, g in self._graphs.items():
            group = [u for u in self.alive() if u.type.name == name]
            if not group:
                continue
            forb = self._forbidden(sim, group[0].type.buffer).ravel()
            m = ~forb[g.dst]
            mat = csr_matrix((g.cost[m], (g.src[m], g.dst[m])), shape=(g.n, g.n))
            sources = [u.pos[0] * w + u.pos[1] for u in group]
            d, p = dijkstra(mat, directed=True, indices=sources, return_predecessors=True)
            for k, u in enumerate(group):
                self._dist[u.id], self._pred[u.id] = d[k], p[k]

    def stand_cell(self, u: Unit, target: Cell, reach: int | None = None) -> tuple[Cell, float] | None:
        """Cheapest cell from which `target` is within action range, with its travel cost."""
        reach = u.type.range if reach is None else reach
        h, w = self.env.shape
        r0, r1 = max(0, target[0] - reach), min(h, target[0] + reach + 1)
        c0, c1 = max(0, target[1] - reach), min(w, target[1] + reach + 1)
        sub = self._dist[u.id].reshape(h, w)[r0:r1, c0:c1]
        k = int(np.argmin(sub))
        best = float(sub.ravel()[k])
        if not np.isfinite(best):
            return None
        return (r0 + k // sub.shape[1], c0 + k % sub.shape[1]), best

    def eta_steps(self, u: Unit, target: Cell, reach: int | None = None) -> float:
        s = self.stand_cell(u, target, reach)
        return float("inf") if s is None else s[1] / u.type.speed

    def _path(self, u: Unit, goal: Cell) -> list[Cell]:
        w = self.env.shape[1]
        pred, node, start = self._pred[u.id], goal[0] * w + goal[1], u.pos[0] * w + u.pos[1]
        out: list[Cell] = []
        while node != start:
            out.append((node // w, node % w))
            node = int(pred[node])
        return out[::-1]

    def assign(self, assignments: dict[int, Assignment], sim: Simulation) -> None:
        for u in self.alive():
            a = assignments.get(u.id)
            t = u.type
            if t.tank > 0 and u.tank < t.water_per_cell and u.refill_left == 0:
                a = Assignment(u.id, "refill", self.depot, reason="tank empty: returning to depot")
            u.path = []
            if a is None or a.kind == "hold":
                u.assignment = a
                continue
            anchor: Cell | None
            if a.kind == "break":
                cells = tuple(c for c in a.cells if sim.state[c] == UNBURNT)
                a = replace(a, cells=cells)
                anchor = cells[0] if cells else None
                reach = t.range
            else:
                anchor = a.cell
                reach = 0 if a.kind == "refill" else t.range
            stand = None if anchor is None else self.stand_cell(u, anchor, reach)
            if stand is None:
                u.assignment = Assignment(u.id, "hold", reason=f"{a.kind} target unreachable")
                continue
            u.path = self._path(u, stand[0])
            u.assignment = replace(a, eta_steps=stand[1] / t.speed)

    # --------------------------------------------------------------- execution
    def _event(self, **kw: object) -> None:
        if self.log:
            self.events.append({"step": self.step_count, **kw})

    def _act(self, u: Unit, sim: Simulation) -> bool:
        t, a = u.type, u.assignment
        h, w = self.env.shape
        r, c = u.pos
        r0, r1, c0, c1 = max(0, r - t.range), min(h, r + t.range + 1), max(0, c - t.range), min(w, c + t.range + 1)
        if t.action == "attack":
            if a is not None and a.kind == "refill":
                return False
            window = sim.state[r0:r1, c0:c1] == BURNING
            cells = [(r0 + i, c0 + j) for i, j in np.argwhere(window)]
            n_max = min(t.capacity, u.tank // t.water_per_cell)
            if not cells or n_max <= 0:
                return False
            anchor = a.cell if a is not None and a.cell is not None else u.pos
            cells.sort(key=lambda x: (x[0] - anchor[0]) ** 2 + (x[1] - anchor[1]) ** 2)
            chosen = cells[:n_max]
            cost = len(chosen) * t.water_per_cell
            u.tank -= cost
            u.water_used += cost
        else:
            if a is None or a.kind != "break":
                return False
            chosen = [x for x in a.cells
                      if r0 <= x[0] < r1 and c0 <= x[1] < c1 and sim.state[x] == UNBURNT][: t.capacity]
            if not chosen:
                return False
        mask = np.zeros(self.env.shape, dtype=bool)
        for x in chosen:
            mask[x] = True
        sim.suppress(mask)
        u.cooldown_left = t.cooldown
        u.actions += 1
        u.status = "acting"
        self._event(unit=u.id, type="act", action=t.action, cells=list(chosen), tank=u.tank)
        return True

    def _move(self, u: Unit, sim: Simulation, forb: dict[int, np.ndarray]) -> None:
        t = u.type
        budget, moved = t.speed, False
        while u.path:
            nxt = u.path[0]
            dr, dc = nxt[0] - u.pos[0], nxt[1] - u.pos[1]
            slope = abs(self.env.elevation[nxt] - self.env.elevation[u.pos]) / (
                self.env.cell_size_m * np.hypot(dr, dc))
            step_cost = np.hypot(dr, dc) * (1.0 if t.kind == "air" else 1.0 + 2.0 * slope)
            if forb[t.buffer][nxt]:
                self._event(unit=u.id, type="blocked", cell=list(nxt))
                break
            if step_cost > budget + 1e-9:
                break
            budget -= step_cost
            u.pos = nxt
            u.path.pop(0)
            u.distance_m += self.env.cell_size_m * float(np.hypot(dr, dc))
            moved = True
        u.status = "moving" if moved else ("idle" if not u.path else "waiting")
        if moved:
            self._event(unit=u.id, type="move", to=list(u.pos), budget_used=t.speed - budget)

    def step(self, sim: Simulation) -> None:
        forb = {b: self._forbidden(sim, b) for b in {u.type.buffer for u in self.alive()}}
        for u in self.alive():
            u.steps_alive += 1
            t, a = u.type, u.assignment
            if u.refill_left > 0:
                u.refill_left -= 1
                u.busy_steps += 1
                u.status = "refilling"
                if u.refill_left == 0:
                    u.tank = t.tank
                continue
            ready = u.cooldown_left == 0
            if not ready:
                u.cooldown_left -= 1
            if a is not None and a.kind == "refill" and u.pos == self.depot and t.refill > 0:
                u.refill_left = t.refill
                u.busy_steps += 1
                u.status = "refilling"
                self._event(unit=u.id, type="refill_start", pos=list(u.pos))
                continue
            if ready and self._act(u, sim):
                u.busy_steps += 1
                continue
            self._move(u, sim, forb)
            if u.status == "moving":
                u.busy_steps += 1
            if not ready:
                u.status = "cooling" if u.status != "moving" else u.status
        self.step_count += 1

    def check_safety(self, sim: Simulation) -> int:
        """Suspend units whose cell caught fire. Returns the number lost this step."""
        lost = 0
        for u in self.alive():
            if sim.state[u.pos] == BURNING:
                u.suspended = True
                u.status = "suspended"
                u.path = []
                self.violations += 1
                lost += 1
                self._event(unit=u.id, type="suspended", cell=list(u.pos))
        return lost

    def travel_m(self) -> float:
        return float(sum(u.distance_m for u in self.units))

    def water_used(self) -> int:
        return int(sum(u.water_used for u in self.units))

    def actions(self) -> int:
        return int(sum(u.actions for u in self.units))
