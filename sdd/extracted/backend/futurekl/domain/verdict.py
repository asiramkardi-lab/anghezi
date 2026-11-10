"""Sanity verdict rule (Article VI: only this rule issues verdicts)."""
from __future__ import annotations
import numpy as np
from scipy import stats


def wilcoxon_greater(x, y) -> float:
    """One-sided paired Wilcoxon p-value for H1: x > y. Returns 1.0 if undefined."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, y, alternative="greater", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def sanity_verdict(top, rand, bottom, alpha: float = 0.05, min_n: int = 5) -> dict:
    top, rand, bottom = (np.asarray(v, float) for v in (top, rand, bottom))
    n = len(top)
    stats_ = {
        "n": n,
        "mean_top": float(top.mean()) if n else None,
        "mean_random": float(rand.mean()) if n else None,
        "mean_bottom": float(bottom.mean()) if n else None,
        "p_top_gt_random": wilcoxon_greater(top, rand) if n else 1.0,
        "p_random_gt_bottom": wilcoxon_greater(rand, bottom) if n else 1.0,
        "p_top_gt_bottom": wilcoxon_greater(top, bottom) if n else 1.0,
        "p_random_gt_top": wilcoxon_greater(rand, top) if n else 1.0,
        "alpha": alpha,
    }
    if n < min_n:
        label = "insufficient"
    elif stats_["mean_top"] > stats_["mean_random"]:
        label = "strong" if stats_["p_top_gt_random"] < alpha else "weak"
    elif stats_["mean_top"] < stats_["mean_random"] and stats_["p_random_gt_top"] < alpha:
        label = "inverted"
    else:
        label = "no_signal"
    stats_["label"] = label
    stats_["order_ok"] = bool(n and stats_["mean_top"] > stats_["mean_random"] > stats_["mean_bottom"])
    return stats_
