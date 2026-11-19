"""X4 (confidence intervals, paired tests, method redundancy) and X8 (criterion validity) computed
offline from paper_bench result files: result["items"][i]["methods"][name] = {spearman, delta_nll, jaccard}."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
from scipy.stats import kendalltau

from .stats_core import bootstrap_ci, holm, nanmean, paired_wilcoxon, spearman

NO_SCORE = {"full_kv", "first_k", "last_k"}          # rank-metrics undefined for these


def _table(result: dict, metric: str) -> Dict[str, np.ndarray]:
    items = [it for it in result.get("items", []) if it.get("methods")]
    names = sorted({m for it in items for m in it["methods"]})
    return {m: np.array([(it["methods"].get(m) or {}).get(metric, np.nan) if (it["methods"].get(m) or {}).get(metric) is not None
                         else np.nan for it in items], float) for m in names}


def analyze_matrix(result: dict, label: str = "") -> dict:
    sp, ja, dn = _table(result, "spearman"), _table(result, "jaccard"), _table(result, "delta_nll")
    names = sorted(dn)
    n_items = len(next(iter(dn.values()))) if dn else 0
    out = {"label": label, "n_items": n_items, "methods": {}, "paired_vs_last_k": {}, "paired_vs_random": {},
           "near_duplicates": [], "criterion_validity": {}}
    for m in names:
        out["methods"][m] = {"spearman": bootstrap_ci(sp[m]), "jaccard": bootstrap_ci(ja[m]),
                             "delta_nll": bootstrap_ci(dn[m])}
    for ref, key, higher in (("last_k", "paired_vs_last_k", None), ("random", "paired_vs_random", None)):
        if ref not in ja:
            continue
        praw, effect = {}, {}
        for m in names:
            if m == ref:
                continue
            p = paired_wilcoxon(ja[m], ja[ref])
            praw[m] = p
            effect[m] = nanmean(ja[m] - ja[ref])
        adj = holm({k: v for k, v in praw.items() if v is not None})
        out[key] = {m: {"mean_jaccard_diff": effect[m], "p": praw[m], "p_holm": adj.get(m)} for m in praw}
    # redundancy: methods whose per-item spearman vectors are (almost) identical
    scored = [m for m in names if m not in NO_SCORE and np.isfinite(sp[m]).sum() >= 5]
    for a, b in combinations(scored, 2):
        ok = np.isfinite(sp[a]) & np.isfinite(sp[b])
        if ok.sum() >= 5:
            r = spearman(sp[a][ok], sp[b][ok])
            if np.isfinite(r) and (r > 0.98 or np.allclose(sp[a][ok], sp[b][ok], atol=1e-6)):
                out["near_duplicates"].append({"a": a, "b": b, "r": r})
    out["effective_independent_methods"] = len(scored) - len(out["near_duplicates"])
    # X8: does agreement with the oracle predict downstream damage (lower delta_nll)?
    xs, ys_, js = [], [], []
    for m in scored:
        ok = np.isfinite(sp[m]) & np.isfinite(dn[m])
        xs += sp[m][ok].tolist()
        ys_ += dn[m][ok].tolist()
        js += ja[m][ok].tolist()
    cv = {"n_pairs": len(xs)}
    if len(xs) > 10:
        cv["spearman_vs_delta_nll"] = spearman(xs, ys_)          # expected NEGATIVE if the oracle is valid
        cv["jaccard_vs_delta_nll"] = spearman(js, ys_)
    taus = []
    for i in range(n_items):                                     # within-item: rank methods two ways
        a = [(sp[m][i], dn[m][i]) for m in scored if np.isfinite(sp[m][i]) and np.isfinite(dn[m][i])]
        if len(a) >= 5:
            t = kendalltau([x for x, _ in a], [-y for _, y in a]).statistic
            if np.isfinite(t):
                taus.append(t)
    cv["within_item_kendall"] = bootstrap_ci(taus)
    cv["verdict"] = ("supported" if cv.get("spearman_vs_delta_nll", 0) is not None and cv.get("spearman_vs_delta_nll", 0) < -0.3
                     and cv["within_item_kendall"]["mean"] > 0.2 else
                     "not_supported" if len(xs) > 10 else "insufficient_data")
    out["criterion_validity"] = cv
    return out
