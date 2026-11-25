#!/usr/bin/env python
"""Diagnostic for thesis band 47 (err.md 2.4): why did per-method delta-NLL roughly
halve between the reference run (seed 7, table 6.2) and the unified run (seed 11)?

The review asked for a prompt-by-prompt comparison of the two runs. Both runs store
per-item results keyed by the suite row index (`idx`), so the join is exact:

  reference : proposal_eval/logs/api/G3_pbw_<model>.json   (result.items[])
  unified   : results/experiments_full_20261120/matrix/raw/matrix__<model>.json

Outputs results/dnll_scale_drift_diag.json with:
  * item-set overlap and category composition of the two prompt samples;
  * paired per-item delta-NLL (common valid items) per probe method + Wilcoxon;
  * per-category paired means, to see whether the shift is category-driven;
  * N and m (m_eff) distributions and the ratio-vs-N trend, to test the
    truncation / horizon hypotheses.
CPU only, reads stored JSON.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REF_DIR = ROOT / "proposal_eval" / "logs" / "api"
UNI_DIR = ROOT / "results" / "experiments_full_20261120" / "matrix" / "raw"
OUT = ROOT / "results" / "dnll_scale_drift_diag.json"

MODELS = {
    "gemma-3-4b-pt": ("G3_pbw_gemma-3-4b-pt.json", "matrix__gemma-3-4b-pt.json"),
    "Qwen2.5-3B-Instruct": ("G3_pbw_Qwen2.5-3B-Instruct.json", "matrix__Qwen2.5-3B-Instruct.json"),
    "Hermes-3-Llama-3.1-8B": ("G3_pbw_Hermes-3-Llama-3.1-8B.json", "matrix__Hermes-3-Llama-3.1-8B.json"),
}
PROBES = ["last_k", "h2o", "streaming_llm", "random", "first_k", "mmr_greedy", "snapkv"]


def wilcoxon_p_greater(diffs: list[float]) -> float | None:
    """One-sided Wilcoxon signed-rank (H1: unified < reference => diffs<0 favors run B).
    Normal approximation with tie correction; None if n < 6."""
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n < 6:
        return None
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_neg = sum(r for r, d in zip(ranks, nz) if d < 0)
    mu = n * (n + 1) / 4.0
    sigma2 = n * (n + 1) * (2 * n + 1) / 24.0
    try:
        from math import erf, sqrt
        z = (w_neg - mu) / sqrt(sigma2)
        return 0.5 * (1.0 + erf(z / sqrt(2.0)))  # P(W_neg >= observed) upper-tail on negatives
    except Exception:
        return None


def items_by_idx(doc: dict) -> dict[int, dict]:
    out = {}
    for it in doc.get("items", []):
        if isinstance(it, dict) and "idx" in it and it.get("methods"):
            out[it["idx"]] = it
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def analyse(model: str, ref_file: str, uni_file: str) -> dict:
    ref = json.loads((REF_DIR / ref_file).read_text(encoding="utf-8"))
    ref = ref.get("result") or ref
    uni = json.loads((UNI_DIR / uni_file).read_text(encoding="utf-8"))
    R, U = items_by_idx(ref), items_by_idx(uni)
    common = sorted(set(R) & set(U))

    res: dict = {
        "model": model,
        "meta": {
            "ref": {k: ref.get(k) for k in ("seed", "n_items_ok", "m_requested", "frac", "scheme")},
            "uni": {k: uni.get(k) for k in ("seed", "n_items_ok", "m_requested", "frac", "scheme",
                                            "truncate_side", "use_cache_mode")},
        },
        "items": {"ref_valid": len(R), "uni_valid": len(U), "common_valid": len(common),
                  "ref_only": sorted(set(R) - set(U))[:12], "uni_only": sorted(set(U) - set(R))[:12]},
        "category_composition": {},
        "paired": {},
        "per_category_last_k": {},
        "length_trend": {},
    }
    for tag, D in (("ref", R), ("uni", U)):
        comp: dict[str, int] = {}
        for it in D.values():
            comp[it.get("category", "?")] = comp.get(it.get("category", "?"), 0) + 1
        res["category_composition"][tag] = comp

    # N / m_eff distributions on the common set
    for tag, D in (("ref", R), ("uni", U)):
        res[f"N_dist_{tag}"] = {"mean": round(mean([D[i].get("N") for i in common]), 1),
                                "min": min(D[i].get("N", 0) for i in common),
                                "max": max(D[i].get("N", 0) for i in common)}
        res[f"m_dist_{tag}"] = {"mean": round(mean([D[i].get("m") for i in common]), 2),
                                "min": min(D[i].get("m", 0) for i in common),
                                "max": max(D[i].get("m", 0) for i in common)}

    for m in PROBES:
        rp, up, diffs = [], [], []
        for i in common:
            a = (R[i]["methods"].get(m) or {}).get("delta_nll")
            b = (U[i]["methods"].get(m) or {}).get("delta_nll")
            if a is None or b is None:
                continue
            rp.append(a); up.append(b); diffs.append(b - a)
        if not diffs:
            continue
        res["paired"][m] = {
            "n": len(diffs),
            "ref_mean": round(statistics.fmean(rp), 3),
            "uni_mean": round(statistics.fmean(up), 3),
            "mean_diff": round(statistics.fmean(diffs), 3),
            "median_diff": round(statistics.median(diffs), 3),
            "n_lower_in_uni": sum(1 for d in diffs if d < 0),
            "n_higher_in_uni": sum(1 for d in diffs if d > 0),
            "wilcoxon_p_uni_lower": wilcoxon_p_greater(diffs),
            "ratio_uni_over_ref": round(statistics.fmean(up) / statistics.fmean(rp), 3)
            if statistics.fmean(rp) else None,
        }

    # Kitagawa (symmetric) decomposition of the aggregate gap per method:
    #   mean_ref - mean_uni = sum_c (w_ref,c - w_uni,c) * (x_ref,c + x_uni,c)/2   [composition]
    #                       + sum_c (w_ref,c + w_uni,c)/2 * (x_ref,c - x_uni,c)   [within-category]
    for m in PROBES:
        cats = sorted({R[i].get("category") for i in R} | {U[i].get("category") for i in U})
        comp_eff = rate_eff = 0.0
        per_cat = {}
        nR = nU = 0
        cm = {}
        for c in cats:
            rvals = [(it["methods"].get(m) or {}).get("delta_nll")
                     for it in R.values() if it.get("category") == c]
            uvals = [(it["methods"].get(m) or {}).get("delta_nll")
                     for it in U.values() if it.get("category") == c]
            rvals = [v for v in rvals if v is not None]
            uvals = [v for v in uvals if v is not None]
            cm[c] = (rvals, uvals)
            nR += len(rvals); nU += len(uvals)
        for c, (rvals, uvals) in cm.items():
            xr = statistics.fmean(rvals) if rvals else None
            xu = statistics.fmean(uvals) if uvals else None
            wr, wu = len(rvals) / max(nR, 1), len(uvals) / max(nU, 1)
            if xr is None and xu is None:
                continue
            if xr is None:
                xr = xu
            if xu is None:
                xu = xr
            comp_eff += (wr - wu) * (xr + xu) / 2.0
            rate_eff += (wr + wu) / 2.0 * (xr - xu)
            if rvals and uvals:
                per_cat[c] = {"n_ref": len(rvals), "n_uni": len(uvals),
                              "ref": round(xr, 3), "uni": round(xu, 3)}
        allr = [(it["methods"].get(m) or {}).get("delta_nll") for it in R.values()]
        allu = [(it["methods"].get(m) or {}).get("delta_nll") for it in U.values()]
        allr = [v for v in allr if v is not None]; allu = [v for v in allu if v is not None]
        if allr and allu:
            gap = statistics.fmean(allr) - statistics.fmean(allu)
            res.setdefault("kitagawa", {})[m] = {
                "gap_ref_minus_uni": round(gap, 3),
                "composition_effect": round(comp_eff, 3),
                "within_category_effect": round(rate_eff, 3),
                "composition_share": round(comp_eff / gap, 2) if abs(gap) > 1e-9 else None,
                "per_category_both": per_cat}

    # per-category split for last_k and random: is the shift composition-driven?
    for m in ("last_k", "random"):
        for cat in sorted({R[i].get("category") for i in common}):
            idx = [i for i in common if R[i].get("category") == cat]
            rp = [(R[i]["methods"].get(m) or {}).get("delta_nll") for i in idx]
            up = [(U[i]["methods"].get(m) or {}).get("delta_nll") for i in idx]
            if mean(rp) is not None and mean(up) is not None:
                res["per_category_last_k"][f"{m}:{cat}"] = {
                    "n": len(idx), "ref": round(mean(rp), 3), "uni": round(mean(up), 3),
                    "N_mean_ref": round(mean([R[i]["N"] for i in idx]), 0),
                    "N_mean_uni": round(mean([U[i]["N"] for i in idx]), 0)}

    # ratio-vs-length trend for last_k on common items (tests the truncation hypothesis)
    pts = []
    for i in common:
        a = (R[i]["methods"].get("last_k") or {}).get("delta_nll")
        b = (U[i]["methods"].get("last_k") or {}).get("delta_nll")
        if a and b and a > 0.05:
            pts.append((R[i]["N"], b / a, R[i].get("m"), U[i].get("m")))
    if pts:
        pts.sort()
        k = max(3, len(pts) // 3)
        buckets = [g for g in (pts[:k], pts[k:2 * k], pts[2 * k:]) if g]
        res["length_trend"]["buckets"] = [
            {"N_range": [round(g[0][0]), round(g[-1][0])], "n": len(g),
             "mean_ratio": round(statistics.fmean([x[1] for x in g]), 3),
             "m_mean_ref": round(statistics.fmean([x[2] for x in g]), 1),
             "m_mean_uni": round(statistics.fmean([x[3] for x in g]), 1)}
            for g in buckets]
    return res


def main() -> None:
    out = {"generated": "band 47 diagnostic (err.md 2.4)", "models": {}}
    for model, (rf, uf) in MODELS.items():
        if not (REF_DIR / rf).exists() or not (UNI_DIR / uf).exists():
            out["models"][model] = {"error": "missing input"}
            continue
        out["models"][model] = analyse(model, rf, uf)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    g = out["models"].get("gemma-3-4b-pt", {})
    print(f"common valid items (gemma): {g.get('items', {}).get('common_valid')}")
    for m, s in (g.get("paired") or {}).items():
        print(f"  {m:14s} n={s['n']:2d} ref={s['ref_mean']:6.3f} uni={s['uni_mean']:6.3f} "
              f"ratio={s['ratio_uni_over_ref']} lower_in_uni={s['n_lower_in_uni']}/{s['n']} "
              f"p={s['wilcoxon_p_uni_lower']}")
    print("  Kitagawa (whole sets, gap = ref - uni):")
    for m, s in (g.get("kitagawa") or {}).items():
        print(f"  {m:14s} gap={s['gap_ref_minus_uni']:+.3f} composition={s['composition_effect']:+.3f} "
              f"({s['composition_share']:.0%}) within-cat={s['within_category_effect']:+.3f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
