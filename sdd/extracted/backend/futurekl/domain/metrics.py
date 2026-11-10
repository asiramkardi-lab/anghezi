"""Ranking metrics. Article I: pure numpy/scipy, no web/DB imports."""
from __future__ import annotations
import numpy as np
from scipy import stats


def _pair(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def _degenerate(a, b) -> bool:
    return len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0


def spearman(a, b):
    """Spearman rho; None when undefined (constant scores, <3 points)."""
    a, b = _pair(a, b)
    return None if _degenerate(a, b) else float(stats.spearmanr(a, b).statistic)


def kendall(a, b):
    a, b = _pair(a, b)
    return None if _degenerate(a, b) else float(stats.kendalltau(a, b).statistic)


def top_indices(scores, k: int, candidates=None) -> np.ndarray:
    """k highest-scoring indices; ties broken by lower index (deterministic)."""
    s = np.asarray(scores, dtype=float)
    cand = np.flatnonzero(np.isfinite(s)) if candidates is None else np.asarray(candidates, dtype=int)
    cand = cand[np.isfinite(s[cand])]
    order = cand[np.lexsort((cand, -s[cand]))]
    return order[: max(0, k)]


def jaccard(a, b):
    sa, sb = set(map(int, a)), set(map(int, b))
    return None if not (sa | sb) else len(sa & sb) / len(sa | sb)


def recall_at_k(true_idx, pred_idx):
    t = set(map(int, true_idx))
    return None if not t else len(t & set(map(int, pred_idx))) / len(t)
