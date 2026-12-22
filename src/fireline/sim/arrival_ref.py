"""Independent minimum-travel-time reference (Dijkstra) for cross-checking the automaton.

Edge weight s->t = expected waiting time in steps = 1 / p_edge (mean of the geometric distribution the CA draws from).
Dijkstra gives the minimum over paths of summed MEANS. The CA's ensemble-mean arrival time is lower than this by Jensen's
inequality (the minimum of random times has a smaller mean than the minimum of means), so the two are compared by rank
correlation and by a bounded ratio, not by equality.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .core_env import Env
from .engine import DIRS, EdgeCache, SimParams, Wind, apply_events  # noqa: F401


def travel_times(env: Env, sources: list[tuple[int, int]], speed: float, deg: float, params: SimParams | None = None) -> np.ndarray:
    params = params or SimParams()
    P = EdgeCache(env, params).get(speed, deg, 0.0)
    R, C = env.shape
    rows, cols, w = [], [], []
    idx = np.arange(R * C).reshape(R, C)
    for k, (dr, dc) in enumerate(DIRS):
        tr, tc = np.indices((R, C))
        sr, sc = tr - dr, tc - dc
        ok = (sr >= 0) & (sr < R) & (sc >= 0) & (sc < C) & (P[k] > 1e-9)
        rows.append(idx[sr[ok], sc[ok]])
        cols.append(idx[tr[ok], tc[ok]])
        w.append(1.0 / P[k][ok])
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(R * C, R * C)).tocsr()
    d = dijkstra(g, directed=True, indices=[r * C + c for r, c in sources], min_only=True)
    return d.reshape(R, C)
