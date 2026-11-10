"""Top / random / bottom group selection with an identical budget."""
from __future__ import annotations
import numpy as np
from .metrics import top_indices


def budget_k(n_candidates: int, frac: float) -> int:
    if not (0 < frac <= 0.5):
        raise ValueError("frac must satisfy 0 < frac <= 0.5 (top and bottom must not overlap)")
    return max(1, int(round(n_candidates * frac)))


def candidate_indices(scores, sink: int) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    idx = np.arange(len(s))
    return idx[(idx >= sink) & np.isfinite(s)]


def select_groups(scores, sink: int, frac: float, seed: int) -> dict[str, list[int]]:
    cand = candidate_indices(scores, sink)
    if len(cand) < 2:
        raise ValueError("not enough candidate tokens")
    k = min(budget_k(len(cand), frac), len(cand) // 2)
    order = top_indices(scores, len(cand), cand)          # best -> worst
    rng = np.random.default_rng(seed)
    rand = rng.choice(cand, size=k, replace=False)
    return {
        "top": sorted(map(int, order[:k])),
        "random": sorted(map(int, rand)),
        "bottom": sorted(map(int, order[-k:])),
    }
