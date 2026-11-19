"""Pure numpy/scipy statistics used by the experiments (no torch needed -> unit-testable anywhere)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

SINK = 4


def budget_k(n: int, frac: float, sink: int = SINK) -> int:
    """Identical to backend oracle: K = min(max(1, round(frac*N)), max(N-sink, 1))."""
    return min(max(1, int(round(frac * n))), max(n - sink, 1))


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) < 4 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _resid(y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    A = np.c_[np.ones(len(y)), Z]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return y - A @ coef


def partial_spearman(y, x, controls: Sequence[Sequence[float]]) -> float:
    """Spearman correlation of y and x after removing (linearly, on ranks) the controls."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    Z = np.column_stack([rankdata(np.asarray(c, float)) for c in controls])
    ry, rx = _resid(rankdata(y), Z), _resid(rankdata(x), Z)
    if ry.std() < 1e-12 or rx.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ry, rx)[0, 1])


def r2_rank(y, regressors: Sequence[Sequence[float]]) -> float:
    """Share of the variance of rank(y) explained by the ranks of the regressors."""
    y = rankdata(np.asarray(y, float))
    Z = np.column_stack([rankdata(np.asarray(c, float)) for c in regressors])
    res = _resid(y, Z)
    tot = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


def top_set(score, k: int, start: int = SINK) -> set:
    score = np.asarray(score, float)
    idx = np.arange(start, len(score))
    return set(idx[np.argsort(-score[start:], kind="stable")[:k]].tolist())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def recall_at_k(score, oracle, frac: float = 0.2, sink: int = SINK) -> float:
    k = budget_k(len(oracle), frac, sink)
    t, o = top_set(score, k, sink), top_set(oracle, k, sink)
    return len(t & o) / k


def nanmean(v) -> float:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return float(v.mean()) if len(v) else float("nan")


def bootstrap_ci(values, B: int = 4000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    items = sorted(((k, p) for k, p in pvals.items() if p is not None and np.isfinite(p)),
                   key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_wilcoxon(x, y, alternative: str = "two-sided") -> Optional[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or np.allclose(x, y):
        return None
    try:
        return float(wilcoxon(x, y, alternative=alternative).pvalue)
    except Exception:
        return None


def levenshtein(a: Sequence[int], b: Sequence[int]) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_edit(a: Sequence[int], b: Sequence[int]) -> float:
    d = max(len(a), len(b))
    return levenshtein(a, b) / d if d else 0.0
