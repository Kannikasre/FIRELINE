"""Deterministic minimum-travel-time reference (Dijkstra on the 8-neighbour graph).

Edge time i -> j is d_ij / R_ij using the rates of the source cell under fixed
weather and moisture. It is an independent implementation of the same spread law.
"""
from __future__ import annotations

import heapq

import numpy as np

from fireline.sim.spread import OFFSETS, distances


def arrival_times(
    rates: np.ndarray, fuel: np.ndarray, ignitions: list[tuple[int, int]], cell_size_m: float = 100.0
) -> np.ndarray:
    """Arrival time in minutes (inf where unreachable). rates has shape [8, H, W]."""
    h, w = fuel.shape
    dist = distances(cell_size_m)
    t = np.full((h, w), np.inf)
    heap: list[tuple[float, int, int]] = []
    for r, c in ignitions:
        t[r, c] = 0.0
        heap.append((0.0, r, c))
    heapq.heapify(heap)
    while heap:
        cur, r, c = heapq.heappop(heap)
        if cur > t[r, c]:
            continue
        for k, (dr, dc) in enumerate(OFFSETS):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < h and 0 <= cc < w) or fuel[rr, cc] == 0:
                continue
            rate = rates[k, r, c]
            if rate <= 0.0:
                continue
            nt = cur + dist[k] / rate
            if nt < t[rr, cc]:
                t[rr, cc] = nt
                heapq.heappush(heap, (nt, rr, cc))
    return t
