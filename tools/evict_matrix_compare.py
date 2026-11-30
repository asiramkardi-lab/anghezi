#!/usr/bin/env python
"""بند 6.16 (بازبین §۲٫۱): مقایسهٔ داور remove در برابر داور evict روی پرسش‌های مشترک.

پس از پایان pass8 (results/experiments_evictmatrix) اجرا می‌شود. خروجی:
results/evict_matrix_compare.json

منطق: خامِ evict روی ۵۰ پرسشِ سوئیت رسمی گرفته شد؛ ماتریسِ مرجعِ remove روی ۴۸ پرسش
(همان دانهٔ 11، پس انتخابِ ۵۰ یک سوپرسِتِ انتخابِ ۴۸ است). در هر دو اجرا پنج پرسشِ
کوتاه (idx 50/51/52/54/56) رد شدند. برای مقایسهٔ سیب‌به‌سیب، هر دو ماتریس روی
مجموعهٔ پرسش‌هایِ سالمِ مشترک محدود می‌شوند و analyze_matrix دوباره اجرا می‌شود.
سپس همبستگیِ میان‌روشیِ ρ̄ (اسپیرمن و کندال + بازنمونهٔ روش‌ها) و ماندگاریِ
ادعاهایِ «last_k برتر است» (بر پایهٔ جاکاردِ جفتی، چون ρ برای روش‌هایِ جایگاه‌محور
تعریف ندارد) گزارش می‌شود.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.matrix_stats import NO_SCORE, analyze_matrix  # noqa: E402

# پوششِ محیطی (دورِ یازدهم): بازتولید با خامِ محافظت‌شده.
OFFICIAL = Path(os.environ.get("FUTUREKL_EVICT_REMOVE")
                or ROOT / "results/experiments_full_20261120/matrix/raw/matrix__gemma-3-4b-pt.json")
EVICT = Path(os.environ.get("FUTUREKL_EVICT_EVICT")
             or ROOT / "results/experiments_evictmatrix/evict_matrix/raw/evict_matrix__gemma-3-4b-pt.json")
OUT = Path(os.environ.get("FUTUREKL_EVICT_OUT") or ROOT / "results/evict_matrix_compare.json")
MID = "google/gemma-3-4b-pt"


def ok_idx(raw: dict) -> set:
    return {it["idx"] for it in raw.get("items", []) if it.get("methods")}


def restrict(raw: dict, keep: set) -> dict:
    return {"items": [it for it in raw["items"] if it.get("methods") and it["idx"] in keep]}


def method_means(an: dict) -> dict:
    return {m: t["spearman"]["mean"] for m, t in an["methods"].items()}


def bootstrap_method_ci(pairs: list, n: int = 10000, seed: int = 11):
    """CI for cross-method Spearman by resampling methods (pairs = [(rho_rm, rho_ev), ...])."""
    rng = np.random.default_rng(seed)
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    vals = []
    for _ in range(n):
        k = rng.integers(0, len(a), len(a))
        if len(np.unique(a[k])) < 3 or len(np.unique(b[k])) < 3:
            continue
        r = spearmanr(a[k], b[k]).statistic
        if np.isfinite(r):
            vals.append(float(r))
    vals.sort()
    return [float(np.quantile(vals, q)) for q in (0.025, 0.975)]


def main() -> int:
    off = json.loads(OFFICIAL.read_text())
    ev = json.loads(EVICT.read_text())
    common = ok_idx(off) & ok_idx(ev)
    off_a = analyze_matrix(restrict(off, common), MID)
    ev_a = analyze_matrix(restrict(ev, common), MID)

    rm, evm = method_means(off_a), method_means(ev_a)
    scored = sorted(set(rm) & set(evm) - NO_SCORE)
    pairs = [(rm[m], evm[m]) for m in scored if rm[m] is not None and evm[m] is not None]
    names = [m for m in scored if rm[m] is not None and evm[m] is not None]
    rho = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)
    tau = float(kendalltau([p[0] for p in pairs], [p[1] for p in pairs]).statistic)
    ci = bootstrap_method_ci(pairs)
    flips = [m for m, (r, e) in zip(names, pairs) if np.sign(r) != np.sign(e)]
    strong_rm = [m for m, r in zip(names, [p[0] for p in pairs]) if abs(r) >= 0.5]
    strong_ev = [m for m, e in zip(names, [p[1] for p in pairs]) if abs(e) >= 0.5]

    def lastk_claims(an: dict) -> dict:
        pv = an.get("paired_vs_last_k", {})
        return {m: v for m, v in pv.items()}

    kl_rm, kl_ev = lastk_claims(off_a), lastk_claims(ev_a)
    claims = {}
    for m in sorted(set(kl_rm) & set(kl_ev)):
        keep = (kl_rm[m]["mean_jaccard_diff"] > 0) == (kl_ev[m]["mean_jaccard_diff"] > 0)
        claims[m] = {"jaccard_diff_remove": kl_rm[m]["mean_jaccard_diff"],
                     "p_holm_remove": kl_rm[m]["p_holm"],
                     "jaccard_diff_evict": kl_ev[m]["mean_jaccard_diff"],
                     "p_holm_evict": kl_ev[m]["p_holm"],
                     "sign_kept": keep}

    all_idx = ok_idx(off) | ok_idx(ev)
    skipped = {it["idx"] for it in off["items"] + ev["items"] if "error" in it} - all_idx
    out = {
        "counts": {"n_strong_remove": len(strong_rm), "n_strong_evict": len(strong_ev),
                   "n_sign_flips": len(flips), "n_methods_scored": len(names),
                   "claims_kept": sum(1 for c in claims.values() if c["sign_kept"]),
                   "claims_total": len(claims)},
        "protocol": {"model": MID, "cap": 384, "m": 24, "frac": 0.2, "seed": 11,
                     "truncate_side": "left", "suite": "data/test_set.jsonl",
                     "n_common_items": len(common), "common_idx": sorted(common),
                     "skipped_short_idx_both": sorted(skipped)},
        "per_method": {m: {"rho_remove": rm.get(m), "rho_evict": evm.get(m),
                           "dnll_remove": off_a["methods"][m]["delta_nll"]["mean"],
                           "dnll_evict": ev_a["methods"][m]["delta_nll"]["mean"]}
                       for m in sorted(set(rm) | set(evm))},
        "cross_method": {"n_methods": len(names), "spearman": rho, "kendall_tau": tau,
                         "spearman_ci95_by_method_bootstrap": ci, "sign_flips": sorted(flips),
                         "methods_abs_rho_ge_05_remove": sorted(strong_rm),
                         "methods_abs_rho_ge_05_evict": sorted(strong_ev)},
        "last_k_jaccard_claims": claims,
        "analysis_remove": off_a, "analysis_evict": ev_a,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"common items: {len(common)} | cross-method rho: {rho:.3f} CI {ci} tau: {tau:.3f}")
    print(f"sign flips ({len(flips)}): {sorted(flips)}")
    print(f"strong |rho|>=0.5 remove: {sorted(strong_rm)}")
    print(f"strong |rho|>=0.5 evict:  {sorted(strong_ev)}")
    kept = sum(1 for c in claims.values() if c["sign_kept"])
    print(f"last_k jaccard claims: kept sign {kept}/{len(claims)}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
