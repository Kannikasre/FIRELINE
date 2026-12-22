"""From a weighted ensemble to the four target maps, with the Blackout constraints enforced."""
from __future__ import annotations

import numpy as np

from fireline.sim.core_env import load_core_env

from .prior import Ensemble

EPS = 0.002   # probabilities on burnable cells are kept inside [EPS, 1-EPS] (200 members cannot resolve less)


def marginals(ens: Ensemble, w: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """w: None (uniform) or (M, 64, 64) per-cell member weights, each cell's weights summing to 1."""
    c = ens.cutoff
    ind = {"burning": ens.burning(c), "affected": ens.affected(c), "new3": ens.new_affected(3), "new6": ens.new_affected(6)}
    if w is None:
        return {k: v.mean(0) for k, v in ind.items()}
    return {k: (v * w).sum(0) for k, v in ind.items()}


def enforce(m: dict[str, np.ndarray], prev_affected: np.ndarray | None, burnable: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Constraints: affected never reverts (>= previous checkpoint), burning <= affected, new spread only from unaffected cells,
    new3 <= new6, unburnable cells exactly 0, probabilities in [EPS, 1-EPS] on burnable cells."""
    burnable = load_core_env().burnable if burnable is None else burnable
    aff = np.clip(m["affected"], EPS, 1 - EPS)
    if prev_affected is not None:
        aff = np.maximum(aff, prev_affected)
    burn = np.minimum(np.clip(m["burning"], EPS, 1 - EPS), aff)
    n6 = np.minimum(np.clip(m["new6"], EPS, 1 - EPS), 1 - aff)
    n3 = np.minimum(np.clip(m["new3"], EPS, 1 - EPS), n6)
    out = {"burning": burn, "affected": aff, "new3": n3, "new6": n6}
    for k in out:
        out[k] = np.where(burnable, out[k], 0.0)
    return out
