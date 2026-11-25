#!/usr/bin/env python3
"""بازهٔ اطمینان و اصلاح چندگانه برای جدول‌های F3/A3/B3/G3 (بازبین ۲۴ نوامبر، نسخهٔ 4.3).

بدونِ GPU. دو منبع:
  1. proposal_eval/summary3.json — ردیف‌های sanity (F3_*/A3_*) و paper_bench (B3_*/G3_*):
     برای هر مقایسهٔ جفتی، بازهٔ دوقسمتیِ ۹۵٪ نسبتِ پرسش‌هایی که گروهِ اول در آن‌ها
     «بدتر» بود (wilson) + اصلاحِ هلم روی pهای wilcoxon در کلِ خانواده (۲ آزمونِ هر ردیف).
     قیدِ صادقانه: آرایهٔ اختلافِ نمونه‌ای ذخیره نشده، پس بوت‌استرپِ «میانگینِ اختلاف»
     ممکن نیست و بازه روی نسبتِ برندها (آزمونِ علامت) گزارش می‌شود.
  2. results/experiments_full_20261120/matrix/result.json (تنظیمِ واحدِ سه‌مدله):
     میانگینِ ρ/ΔNLL/جاکارد به‌همراه بازه‌های بوت‌استرپِ ذخیره‌شده + pهای هلم‌شدهٔ
     مقایسه‌های جفتیِ ازپیش‌حسابی‌شده (paired_vs_last_k، paired_vs_random).

خروجی: results/table_confidence.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "table_confidence.json"
ALPHA = 0.05
Z = 1.959963984540054  # ۹۵٪ دوطرفه


def wilson(wins: int, n: int) -> tuple[float, float]:
    """بازهٔ دوقسمتیِ ۹۵٪ والسون برای نسبتِ برندها."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = wins / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=lambda k: pvals[k])
    adj, run, m = {}, 0.0, len(keys)
    for rank, k in enumerate(keys):
        run = max(run, min(1.0, (m - rank) * pvals[k]))
        adj[k] = run
    return adj


def sanity_family(summary: dict, prefix: str) -> dict:
    rows = {}
    pmap: dict[str, float] = {}
    for name, r in summary["sanity"].items():
        if not name.startswith(prefix):
            continue
        cells = {}
        for pair, pv in r.get("pairs", {}).items():
            n, wins = pv.get("n", 0), pv.get("wins", 0)
            lo, hi = wilson(wins, n)
            key = f"{name}/{pair}"
            p = pv.get("wilcoxon_p_greater")
            if p is not None:
                pmap[key] = p
            cells[pair] = {
                "n": n, "wins": wins, "win_rate": (wins / n) if n else None,
                "win_rate_ci95": [round(lo, 3), round(hi, 3)],
                "p_wilcoxon": p,
            }
        rows[name] = {"verdict": r.get("verdict"), "n_items": r.get("n_items"), "pairs": cells}
    adj = holm(pmap)
    for name, r in rows.items():
        for pair, c in r["pairs"].items():
            c["p_holm"] = adj.get(f"{name}/{pair}")
            if c["p_holm"] is not None:
                c["sig_holm_005"] = c["p_holm"] < ALPHA
    return {"alpha": ALPHA, "n_tests_holm": len(pmap), "rows": rows}


def matrix_family() -> dict:
    res = json.loads((ROOT / "results" / "experiments_full_20261120" / "matrix" / "result.json").read_text(encoding="utf-8"))["result"]
    out = {}
    for model, v in res["per_model"].items():
        ms = v.get("methods", {})
        methods = {}
        for m, x in ms.items():
            sp, dn, ja = x.get("spearman") or {}, x.get("delta_nll") or {}, x.get("jaccard") or {}
            if sp.get("mean") is None:
                continue
            methods[m] = {
                "rho": round(sp["mean"], 3), "rho_ci95": [round(sp.get("lo", float("nan")), 3), round(sp.get("hi", float("nan")), 3)],
                "dNLL": round(dn["mean"], 3) if dn.get("mean") is not None else None,
                "dNLL_ci95": ([round(dn.get("lo", float("nan")), 3), round(dn.get("hi", float("nan")), 3)] if dn.get("mean") is not None else None),
                "jac": round(ja["mean"], 3) if ja.get("mean") is not None else None,
            }
        pairs = {}
        for ref in ("paired_vs_last_k", "paired_vs_random"):
            pr = v.get(ref) or {}
            pairs[ref] = {
                m: {"mean_jaccard_diff": d.get("mean_jaccard_diff"), "p": d.get("p"), "p_holm": d.get("p_holm")}
                for m, d in pr.items() if isinstance(d, dict)
            }
        out[model] = {"n_items": v.get("n_items"), "methods": methods, "paired_holm": pairs}
    return out


def main() -> int:
    summary = json.loads((ROOT / "proposal_eval" / "summary3.json").read_text(encoding="utf-8"))
    out = {
        "note": "مبنای بازه‌ها: نسبتِ پرسش‌های «بدتر شدن» با فاصلۀ والسون ۹۵٪ و pهای wilcoxon یک‌طرفه با اصلاح هلم در کل خانواده. آرایۀ اختلاف نمونۀ‌ای ذخیره نشده؛ بوت‌استرپ میانگین ممکن نیست (قید متن).",
        "F3_short_sanity": sanity_family(summary, "F3_"),
        "A3_long_sanity": sanity_family(summary, "A3_"),
        "G3_unified_matrix": matrix_family(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    nf = len(out["F3_short_sanity"]["rows"])
    na = len(out["A3_long_sanity"]["rows"])
    print(f"F3 rows={nf} holm_tests={out['F3_short_sanity']['n_tests_holm']}; A3 rows={na}; G3 models={len(out['G3_unified_matrix'])}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
