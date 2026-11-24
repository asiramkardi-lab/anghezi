"""Re-test the short-part sanity verdicts (F3) with the two paired tests + Holm fix.

The original rule called a row "strong" when the mean order top > random > bottom
held and Wilcoxon(top - random) was significant. That let `F3_qwen_mcq` pass even
though its bottom group scored ABOVE the random group. The fix (thesis appendix A,
item 12) replaces the single test with two one-sided paired tests per row
(top vs random, random vs bottom) and Holm correction across the two p-values.

New rule: "strong" only if BOTH adjusted p-values are below 0.05.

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
    out = {"alpha": ALPHA, "rule": "strong iff Holm-adjusted p < 0.05 for BOTH top>random and random>bottom",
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
        # Conservative scope (appendix item 12): only audit rows currently called
        # "strong"; a broken chain downgrades to weak. Non-strong rows are never
        # auto-upgraded by this retest (the recorded verdict stays).
        new = e["verdict"]
        if e["verdict"] == "strong" and not both:
            new = "weak"
            changed.append(key)
        upgrade_candidate = bool(e["verdict"] != "strong" and both)
        out["rows"][key] = {"old": e["verdict"], "new": new, "n": e["n_items"],
                            "p_top_gt_random": p_tr, "adj_top_gt_random": a_tr,
                            "p_random_gt_bottom": p_rb, "adj_random_gt_bottom": a_rb,
                            "mean_diff_bottom_minus_random": rb.get("mean_diff"),
                            "upgrade_candidate_under_new_rule": upgrade_candidate}
    n_strong = sum(1 for r in out["rows"].values() if r["new"] == "strong")
    out["counts_new"] = {"strong": n_strong,
                         "weak": sum(1 for r in out["rows"].values() if r["new"] == "weak"),
                         "none": sum(1 for r in out["rows"].values() if r["new"] == "none")}
    out["downgraded"] = changed
    dst = ROOT / "results" / "f3_paired_holm_retest.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, r in out["rows"].items():
        flag = "  <-- CHANGED" if r["old"] != r["new"] else ""
        print(f"{k:26s} {r['old']:6s} -> {r['new']:6s} | adj p(tr)={r['adj_top_gt_random']:.2g} "
              f"adj p(rb)={r['adj_random_gt_bottom']:.2g}{flag}")
    print("downgraded:", changed or "none", "| new counts:", out["counts_new"])
    print(f"wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
