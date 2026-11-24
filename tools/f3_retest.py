"""Re-test the short-part sanity verdicts (F3) with the two paired tests + Holm fix.

The original rule called a row "strong" when the mean order top > random > bottom
held and Wilcoxon(top - random) was significant. That let `F3_qwen_mcq` pass even
though its bottom group scored ABOVE the random group. The fix (thesis appendix A,
item 12) replaces the single test with two one-sided paired tests per row
(top vs random, random vs bottom) and Holm correction across the two p-values.

Recomputes verdict_v2 exactly as backend/app/verify.py defines it:
"strong" = mean order top > random > bottom AND BOTH adjusted p-values < 0.05;
"weak" = order only; "none" otherwise.

Reads proposal_eval/summary3.json (no GPU needed) and writes
results/f3_paired_holm_retest.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05


def holm(pvals):
    """Holm step-down adjusted p-values; returns list aligned with input order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    m = len(pvals)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main() -> None:
    summary = json.loads((ROOT / "proposal_eval" / "summary3.json").read_text(encoding="utf-8"))
    sanity = summary["sanity"]
    out = {"alpha": ALPHA, "rule": "verdict_v2: strong iff order top>random>bottom AND both Holm-adjusted one-sided p < 0.05; weak iff order only",
           "rows": {}}
    changed = []
    for key, e in sanity.items():
        pairs = e.get("pairs") or {}
        tr = pairs.get("top_vs_random") or {}
        rb = pairs.get("random_vs_bottom") or {}
        p_tr, p_rb = tr.get("wilcoxon_p_greater"), rb.get("wilcoxon_p_greater")
        if p_tr is None or p_rb is None:
            continue
        a_tr, a_rb = holm([p_tr, p_rb])
        both = a_tr < ALPHA and a_rb < ALPHA
        m_top = (e.get("top") or {}).get("mean")
        m_rnd = (e.get("random") or {}).get("mean")
        m_bot = (e.get("bottom") or {}).get("mean")
        order_ok = m_top is not None and m_top > m_rnd > m_bot
        # Full verdict_v2 exactly as backend/app/verify.py implements it:
        # strong = order_ok AND both Holm-adjusted one-sided tests < 0.05;
        # weak = order_ok only; none otherwise.
        new = "strong" if (order_ok and both) else ("weak" if order_ok else "none")
        if new != e["verdict"]:
            changed.append(key)
        out["rows"][key] = {"old": e["verdict"], "new": new, "n": e["n_items"],
                            "order_ok": order_ok,
                            "means": [m_top, m_rnd, m_bot],
                            "p_top_gt_random": p_tr, "adj_top_gt_random": a_tr,
                            "p_random_gt_bottom": p_rb, "adj_random_gt_bottom": a_rb}
    def counts(prefix: str | None) -> dict:
        rows = [r for k, r in out["rows"].items() if prefix is None or k.startswith(prefix)]
        return {"strong": sum(1 for r in rows if r["new"] == "strong"),
                "weak": sum(1 for r in rows if r["new"] == "weak"),
                "none": sum(1 for r in rows if r["new"] == "none"), "n": len(rows)}
    out["counts_new_all18"] = counts(None)
    out["counts_new_f3_only"] = counts("F3_")
    out["counts_new"] = out["counts_new_all18"]
    out["downgraded"] = changed
    dst = ROOT / "results" / "f3_paired_holm_retest.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, r in out["rows"].items():
        flag = "  <-- CHANGED" if r["old"] != r["new"] else ""
        print(f"{k:26s} {r['old']:6s} -> {r['new']:6s} | adj p(tr)={r['adj_top_gt_random']:.2g} "
              f"adj p(rb)={r['adj_random_gt_bottom']:.2g}{flag}")
    print("changed:", changed or "none", "| new counts:", out["counts_new"])
    print(f"wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
