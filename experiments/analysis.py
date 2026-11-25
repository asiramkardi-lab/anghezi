"""Pure analysis layer: raw arrays (D matrices etc.) -> result dicts. No torch needed.

The torch-dependent *collectors* live in collect.py; the synthetic generators in synthetic.py
feed the SAME functions, so the whole chain (analysis -> report) can be tested without a GPU.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .stats_core import (SINK, bootstrap_ci, budget_k, jaccard, nanmean, norm_edit,
                         paired_wilcoxon, partial_spearman, r2_rank, spearman, top_set)

# ---- pre-registered decision thresholds (edit BEFORE looking at results, then keep) ----------
PREREG = {
    "x1_material_spearman": 0.99,        # use_cache / batch / kernel changes the ranking if rho < this
    "x1_floor_quantile": 95,             # noise floor = this quantile of |imp_a - imp_b|
    "x2_position_dominant_r2": 0.90,     # R2(rank imp ~ position + swap-profile) >= -> position/locality dominates
    "x2_content_matters_r2": 0.60,       # <= -> content carries a substantial share
    "x6_sanity_alpha": 0.05,
    "x9_trivial_edit": 0.02,             # continuations closer than this are "the same" (vacuous rho)
}


def imp_from_D(D: np.ndarray, skip_first_step: bool = False) -> np.ndarray:
    D = np.asarray(D, float)
    return D[:, 1:].sum(1) if skip_first_step else D.sum(1)


def _full_imp(D: np.ndarray, N: int) -> np.ndarray:
    """imp over all N tokens, sink tokens (first SINK) are never intervened in the real runs."""
    imp = np.zeros(N)
    imp[:len(D)] = imp_from_D(D)[:N]
    return imp


# ======================================================================== X1 noise floor
def analyze_x1(prompts: List[dict]) -> dict:
    """prompts[i] = {"N":int, "D": {"base":(U,m), "repeat":..., "batch1":..., "cache_unset":..., "sdpa":...}}"""
    comps: Dict[str, List[dict]] = {}
    for pr in prompts:
        base = imp_from_D(pr["D"]["base"])
        K = budget_k(len(base), 0.2)
        for name, D in pr["D"].items():
            if name == "base":
                continue
            other = imp_from_D(D)
            a, b = base[SINK:], other[SINK:]
            diff = np.abs(a - b)
            comps.setdefault(name, []).append({
                "spearman": spearman(a, b),
                "jaccard_top20": jaccard(top_set(base, K), top_set(other, K)),
                "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
                "median_rel_err": float(np.median(diff / np.maximum(np.abs(a), 1e-12))),
                "floor": float(np.percentile(diff, PREREG["x1_floor_quantile"])) if len(diff) else 0.0,
                "imp_median": float(np.median(a)),
                "frac_above_floor": float((a > np.percentile(diff, PREREG["x1_floor_quantile"])).mean()),
                "frac_snr3": float((a > 3 * diff).mean()),
                "bitwise_equal": bool(np.array_equal(pr["D"]["base"], D)),
            })
    out = {"comparisons": {}, "n_prompts": len(prompts)}
    for name, rows in comps.items():
        agg = {k: bootstrap_ci([r[k] for r in rows]) for k in
               ("spearman", "jaccard_top20", "median_rel_err", "frac_above_floor", "frac_snr3")}
        agg["max_abs_diff_overall"] = float(max(r["max_abs_diff"] for r in rows))
        agg["floor_mean"] = nanmean([r["floor"] for r in rows])
        agg["imp_median_mean"] = nanmean([r["imp_median"] for r in rows])
        agg["bitwise_equal_all"] = bool(all(r["bitwise_equal"] for r in rows))
        agg["material_ranking_change"] = bool(agg["spearman"]["mean"] < PREREG["x1_material_spearman"])
        out["comparisons"][name] = agg
    rep = out["comparisons"].get("repeat")
    out["deterministic"] = bool(rep and rep["bitwise_equal_all"])
    notes = []
    if rep is not None and not rep["bitwise_equal_all"]:
        notes.append("Two identical runs differ: the pipeline is not deterministic on this machine.")
    for k, v in out["comparisons"].items():
        if k != "repeat" and v["material_ranking_change"]:
            notes.append(f"'{k}' changes the ranking materially (mean rho={v['spearman']['mean']:.3f}).")
    out["notes"] = notes
    out["verdict"] = ("noise_material" if notes else "noise_negligible")
    return out


# ======================================================================== X2 position control
def analyze_x2(prompts: List[dict]) -> dict:
    """prompts[i] = {"N","category","remove_D":(U,m),"swap_D":(U,m),"h2o":(N,) or None}"""
    rows = []
    for pr in prompts:
        N = int(pr["N"])
        c = _full_imp(pr["remove_D"], N)[SINK:]
        s = _full_imp(pr["swap_D"], N)[SINK:]
        pos = np.arange(SINK, N, dtype=float)
        if len(c) < 8:
            continue
        row = {"category": pr.get("category", ""), "N": N,
               "rho_imp_pos": spearman(c, pos), "rho_imp_swap": spearman(c, s),
               "rho_swap_pos": spearman(s, pos),
               "partial_imp_pos_given_swap": partial_spearman(c, pos, [s]),
               "partial_imp_swap_given_pos": partial_spearman(c, s, [pos]),
               "r2_pos": r2_rank(c, [pos]), "r2_swap": r2_rank(c, [s]),
               "r2_both": r2_rank(c, [pos, s])}
        row["content_share"] = 1.0 - row["r2_both"] if np.isfinite(row["r2_both"]) else float("nan")
        h = pr.get("h2o")
        if h is not None:
            h = np.asarray(h, float)[SINK:N]
            row["rho_h2o_imp"] = spearman(h, c)
            row["partial_h2o_imp_given_pos"] = partial_spearman(h, c, [pos])
        rows.append(row)
    keys = [k for k in rows[0] if k not in ("category", "N")] if rows else []
    out = {"n_prompts": len(rows), "rows": rows,
           "overall": {k: bootstrap_ci([r.get(k) for r in rows]) for k in keys}, "by_category": {}}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        out["by_category"][cat] = {"n": len(sub), **{k: nanmean([r.get(k) for r in sub]) for k in keys}}
    r2 = out["overall"].get("r2_both", {}).get("mean", float("nan"))
    if not np.isfinite(r2):
        verdict = "undetermined"
    elif r2 >= PREREG["x2_position_dominant_r2"]:
        verdict = "position_dominant"
    elif r2 <= PREREG["x2_content_matters_r2"]:
        verdict = "content_matters"
    else:
        verdict = "mixed"
    out["verdict"] = verdict
    # [prereg] CI-based verdict (PREREGISTRATION.md, rule X2-CI): the final package is
    # judged on the 95% bootstrap interval of r2_both, not its point mean; anything
    # straddling a threshold stays in the explicit "borderline" band.
    ci = out["overall"].get("r2_both", {})
    lo, hi = ci.get("lo"), ci.get("hi")
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        out["verdict_ci"] = "undetermined"
    elif lo >= PREREG["x2_position_dominant_r2"]:
        out["verdict_ci"] = "position_dominant"
    elif hi <= PREREG["x2_content_matters_r2"]:
        out["verdict_ci"] = "content_matters"
    else:
        out["verdict_ci"] = "borderline"
    out["gate2_recommendation"] = {
        "position_dominant": "Reframe the thesis as a measurement/phenomenology tool (position/locality explains almost all of the oracle).",
        "mixed": "Claim a partially content-sensitive judge; report the position-adjusted residual alongside the raw oracle.",
        "content_matters": "Position does not explain the oracle: the 'valid judge' framing is supported on this evidence.",
        "undetermined": "Not enough valid prompts."}[verdict]
    out["n_below_30_warning"] = len(rows) < 30
    return out


# ======================================================================== X6 evict vs remove
def analyze_x6(prompts: List[dict]) -> dict:
    """prompts[i] = {"N","category","D":{"remove","evict","zero"}, "sanity":{imp_name:{"top","random","bottom"}}}"""
    rows = []
    for pr in prompts:
        N = int(pr["N"])
        K = budget_k(N, 0.2)
        imps = {"remove": _full_imp(pr["D"]["remove"], N),
                "remove_no_step0": np.pad(imp_from_D(pr["D"]["remove"], True), (0, max(0, N - len(pr["D"]["remove"])))),
                "evict": _full_imp(pr["D"]["evict"], N), "zero": _full_imp(pr["D"]["zero"], N)}
        row = {"category": pr.get("category", ""), "N": N}
        for a, b in (("remove", "evict"), ("remove_no_step0", "evict"), ("remove", "zero"), ("evict", "zero")):
            row[f"rho_{a}__{b}"] = spearman(imps[a][SINK:], imps[b][SINK:])
            row[f"jac_{a}__{b}"] = jaccard(top_set(imps[a], K), top_set(imps[b], K))
        pos = np.arange(N, dtype=float)
        for nm, v in imps.items():
            row[f"rho_{nm}__pos"] = spearman(v[SINK:], pos[SINK:])
        rows.append(row)
    keys = [k for k in rows[0] if k not in ("category", "N")] if rows else []
    out = {"n_prompts": len(rows), "overall": {k: bootstrap_ci([r[k] for r in rows]) for k in keys}, "sanity": {}}
    names = sorted({n for pr in prompts for n in pr.get("sanity", {})})
    for nm in names:
        tops = [pr["sanity"][nm]["top"] for pr in prompts if nm in pr.get("sanity", {})]
        rnds = [pr["sanity"][nm]["random"] for pr in prompts if nm in pr.get("sanity", {})]
        bots = [pr["sanity"][nm]["bottom"] for pr in prompts if nm in pr.get("sanity", {})]
        p_tr = paired_wilcoxon(tops, rnds, "greater")
        p_rb = paired_wilcoxon(rnds, bots, "greater")
        order_ok = nanmean(tops) > nanmean(rnds) > nanmean(bots)
        a = PREREG["x6_sanity_alpha"]
        verdict = ("strong" if order_ok and p_tr is not None and p_tr < a else
                   "weak" if order_ok else "none")
        out["sanity"][nm] = {"n": len(tops), "top": nanmean(tops), "random": nanmean(rnds),
                             "bottom": nanmean(bots), "p_top_gt_random": p_tr,
                             "p_random_gt_bottom": p_rb, "verdict": verdict}
    ev = out["sanity"].get("evict", {}).get("verdict")
    out["verdict"] = ("sanity_holds_under_evict" if ev == "strong" else
                      "sanity_weak_under_evict" if ev == "weak" else
                      "sanity_fails_under_evict" if ev else "undetermined")
    return out


# ======================================================================== X9 stability audit
def analyze_x9(prompts: List[dict]) -> dict:
    """prompts[i] = {"N","category","variants":{name:{"edit":float,"m_eff":int,"imp":(N,)}}} ; 'greedy' is the reference."""
    pairs = []
    for pr in prompts:
        ref = np.asarray(pr["variants"]["greedy"]["imp"], float)
        N = len(ref)
        K = budget_k(N, 0.2)
        for nm, v in pr["variants"].items():
            if nm == "greedy":
                continue
            imp = np.asarray(v["imp"], float)
            pairs.append({"prompt": pr.get("id"), "category": pr.get("category", ""), "variant": nm,
                          "edit": float(v["edit"]), "m_eff_ref": int(pr["variants"]["greedy"]["m_eff"]),
                          "m_eff": int(v["m_eff"]), "rho": spearman(ref[SINK:], imp[SINK:]),
                          "jac": jaccard(top_set(ref, K), top_set(imp, K))})
    triv = PREREG["x9_trivial_edit"]
    nontr = [p for p in pairs if p["edit"] > triv]
    out = {"n_pairs": len(pairs), "n_trivial_pairs": len(pairs) - len(nontr),
           "rho_all": bootstrap_ci([p["rho"] for p in pairs]),
           "rho_nontrivial": bootstrap_ci([p["rho"] for p in nontr]),
           "jaccard_nontrivial": bootstrap_ci([p["jac"] for p in nontr]),
           "rho_vs_edit": spearman([p["edit"] for p in nontr], [p["rho"] for p in nontr]) if len(nontr) > 5 else float("nan"),
           "by_variant": {}, "pairs": pairs}
    for v in sorted({p["variant"] for p in pairs}):
        sub = [p for p in pairs if p["variant"] == v]
        out["by_variant"][v] = {"n": len(sub), "edit_mean": nanmean([p["edit"] for p in sub]),
                                "rho": nanmean([p["rho"] for p in sub]), "jac": nanmean([p["jac"] for p in sub])}
    rn = out["rho_nontrivial"]["mean"]
    out["verdict"] = ("vacuous_no_distinct_continuations" if len(nontr) < 5 else
                      "stable" if rn > 0.8 else "moderate" if rn > 0.5 else "continuation_dependent")
    return out
