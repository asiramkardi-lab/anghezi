"""Audit the thesis headline numbers against the raw experiment snapshots.

Every claim below is one printed in رساله_نهایی.md / خلاصه_نتایج.md, paired with
the exact JSON path inside results/experiments_full_20261120 (and the right-trunc
snapshot). Run:

    python3 tools/thesis_numbers_audit.py

Exit code 0 means every thesis number matches the raw data within tolerance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "experiments_full_20261120"
RIGHT = ROOT / "results" / "experiments_full_right_20261121"


def load(step_dir: Path, step: str) -> dict:
    if step.endswith(".json"):  # analysis output stored directly under results/
        return json.loads((ROOT / "results" / step).read_text(encoding="utf-8"))
    return json.loads((step_dir / step / "result.json").read_text(encoding="utf-8"))["result"]


def get(d: dict, path: str):
    """Path with '.' separators; a segment in [brackets] is one literal key
    (for keys that themselves contain dots, e.g. budget '0.05')."""
    cur = d
    i, token = 0, ""
    while i < len(path):
        ch = path[i]
        if ch == "[":  # bracketed literal key, dots included
            if token:
                cur = cur[token]
                token = ""
            j = path.index("]", i)
            cur = cur[path[i + 1 : j]]
            i = j + 1
        elif ch == ".":
            if token:
                cur = cur[token]
                token = ""
            i += 1
        else:
            token += ch
            i += 1
    if token:
        cur = cur[token]
    return cur


# (label, file-dir, step, dotted path, expected, tolerance)
CLAIMS = [
    ("X2 verdict", FULL, "x2", "verdict", "mixed", None),
    ("X2 R2 pos+swap = 0.891", FULL, "x2", "overall.r2_both.mean", 0.891, 0.001),
    ("X2 R2 pos+swap lo = 0.855", FULL, "x2", "overall.r2_both.lo", 0.855, 0.001),
    ("X2 R2 pos+swap hi = 0.923", FULL, "x2", "overall.r2_both.hi", 0.923, 0.001),
    ("X2 R2 pos only = 0.889", FULL, "x2", "overall.r2_pos.mean", 0.889, 0.001),
    ("X2 unexplained share = 0.109", FULL, "x2", "overall.content_share.mean", 0.109, 0.001),
    ("X2 rho(imp,pos) = 0.941", FULL, "x2", "overall.rho_imp_pos.mean", 0.941, 0.001),
    ("X2 h2o raw = -0.655", FULL, "x2", "overall.rho_h2o_imp.mean", -0.655, 0.001),
    ("X2 h2o partial|pos = 0.054", FULL, "x2", "overall.partial_h2o_imp_given_pos.mean", 0.054, 0.001),
    ("X2 n_prompts = 27", FULL, "x2", "n_prompts", 27, None),
    ("X2 right R2 = 0.911", RIGHT, "x2", "overall.r2_both.mean", 0.911, 0.001),
    ("X2 right lo = 0.876", RIGHT, "x2", "overall.r2_both.lo", 0.876, 0.001),
    ("X2 right hi = 0.940", RIGHT, "x2", "overall.r2_both.hi", 0.940, 0.001),
    ("X3 rate cap1024 = 0.625", FULL, "x3", "strong_rate_by_cap.cap1024", 0.625, 1e-9),
    ("X3 rate cap4000 = 0.625", FULL, "x3", "strong_rate_by_cap.cap4000", 0.625, 1e-9),
    ("X3 verdict", FULL, "x3", "verdict", "inconsistency_not_explained_by_cap", None),
    ("X6 rho remove~evict = 0.240", FULL, "x6", "overall.rho_remove__evict.mean", 0.240, 0.001),
    ("X6 rho remove~evict no-step0 = 0.244", FULL, "x6", "overall.rho_remove_no_step0__evict.mean", 0.244, 0.001),
    ("X6 rho remove~zero = 0.316", FULL, "x6", "overall.rho_remove__zero.mean", 0.316, 0.001),
    ("X6 rho evict~zero = 0.546", FULL, "x6", "overall.rho_evict__zero.mean", 0.546, 0.001),
    ("X6 sanity all strong", FULL, "x6", "sanity.evict.verdict", "strong", None),
    ("X6 verdict", FULL, "x6", "verdict", "sanity_holds_under_evict", None),
    ("X9 n_pairs = 44", FULL, "x9", "n_pairs", 44, None),
    ("X9 trivial = 5", FULL, "x9", "n_trivial_pairs", 5, None),
    ("X9 rho nontrivial = 0.937", FULL, "x9", "rho_nontrivial.mean", 0.937, 0.001),
    ("X9 lo = 0.910", FULL, "x9", "rho_nontrivial.lo", 0.910, 0.001),
    ("X9 hi = 0.960", FULL, "x9", "rho_nontrivial.hi", 0.960, 0.001),
    ("X9 n = 39", FULL, "x9", "rho_nontrivial.n", 39, None),
    ("X9 verdict", FULL, "x9", "verdict", "stable", None),
    ("div reverse_kl = 0.999", FULL, "div", "ranking_agreement_vs_kl.reverse_kl", 0.999, 0.001),
    ("div jsd = 0.999", FULL, "div", "ranking_agreement_vs_kl.jsd", 0.999, 0.001),
    ("div verdict", FULL, "div", "verdict", "robust_to_divergence", None),
    ("X5 agreement 0.05 = 0.691", FULL, "x5", "ranking_agreement_vs_ref[0.05]", 0.691, 0.001),
    ("X5 agreement 0.3 = 0.942", FULL, "x5", "ranking_agreement_vs_ref[0.3]", 0.942, 0.001),
    ("X5 verdict", FULL, "x5", "verdict", "budget_sensitive", None),
    ("X1 verdict", FULL, "x1", "verdict", "noise_material", None),
    ("X1 repeat bit-exact", FULL, "x1", "comparisons.repeat.bitwise_equal_all", True, None),
    ("X1 cache_flip bit-exact", FULL, "x1", "comparisons.cache_flip.bitwise_equal_all", True, None),
    ("X1 batch1 rho = 0.987", FULL, "x1", "comparisons.batch1.spearman.mean", 0.987, 0.001),
    ("X1 sdpa rho = 0.989", FULL, "x1", "comparisons.sdpa.spearman.mean", 0.989, 0.001),
    ("surrogate recency = 0.955", FULL, "surrogate", "rebuilt.models.recency(+position).spearman.mean", 0.955, 0.001),
    ("surrogate linear = 0.930", FULL, "surrogate", "rebuilt.models.linear: all features.spearman.mean", 0.930, 0.001),
    ("surrogate verdict", FULL, "surrogate", "verdict", "learned_surrogate_not_better_than_recency", None),
    # --- matrix: X8 criterion validity (section 6.6) ---
    ("X8 verdict", FULL, "matrix", "verdict", "criterion_not_established", None),
    ("X8 gemma rho = -0.284", FULL, "matrix", "per_model.google/gemma-3-4b-pt.criterion_validity.spearman_vs_delta_nll", -0.284, 0.001),
    ("X8 gemma tau = 0.215", FULL, "matrix", "per_model.google/gemma-3-4b-pt.criterion_validity.within_item_kendall.mean", 0.215, 0.001),
    ("X8 gemma tau lo = 0.155", FULL, "matrix", "per_model.google/gemma-3-4b-pt.criterion_validity.within_item_kendall.lo", 0.155, 0.001),
    ("X8 gemma tau hi = 0.273", FULL, "matrix", "per_model.google/gemma-3-4b-pt.criterion_validity.within_item_kendall.hi", 0.273, 0.001),
    ("X8 qwen rho = -0.063", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].criterion_validity.spearman_vs_delta_nll", -0.063, 0.001),
    ("X8 hermes rho = -0.128", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].criterion_validity.spearman_vs_delta_nll", -0.128, 0.001),
    # --- matrix: X4 independence (section 6.7) ---
    ("X4 gemma effective = 15", FULL, "matrix", "per_model.google/gemma-3-4b-pt.effective_independent_methods", 15, None),
    ("X4 qwen effective = 14", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].effective_independent_methods", 14, None),
    ("X4 hermes effective = 14", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].effective_independent_methods", 14, None),
    ("X4 gemma near-dup pairs = 7", FULL, "matrix", "per_model.google/gemma-3-4b-pt.near_duplicates", 7, None),
    ("X4 qwen near-dup pairs = 4", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].near_duplicates", 4, None),
    ("X4 hermes near-dup pairs = 4", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].near_duplicates", 4, None),
    ("matrix gemma n_items = 43", FULL, "matrix", "per_model.google/gemma-3-4b-pt.n_items", 43, None),
    ("matrix qwen n_items = 48", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].n_items", 48, None),
    # --- matrix: headline rows of the gemma table (section 6.8) ---
    ("6.8 streaming_llm rho = 0.646", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.streaming_llm.spearman.mean", 0.646, 0.001),
    ("6.8 streaming_llm lo = 0.633", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.streaming_llm.spearman.lo", 0.633, 0.001),
    ("6.8 streaming_llm hi = 0.658", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.streaming_llm.spearman.hi", 0.658, 0.001),
    ("6.8 streaming_llm jac = 0.826", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.streaming_llm.jaccard.mean", 0.826, 0.001),
    ("6.8 streaming_llm dNLL = 0.785", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.streaming_llm.delta_nll.mean", 0.785, 0.001),
    ("6.8 h2o rho = -0.633", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.h2o.spearman.mean", -0.633, 0.001),
    ("6.8 h2o dNLL = 1.077", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.h2o.delta_nll.mean", 1.077, 0.001),
    ("6.8 random dNLL = 4.576", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.random.delta_nll.mean", 4.576, 0.001),
    ("6.8 mmr rho = -0.602", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.mmr_greedy.spearman.mean", -0.602, 0.001),
    ("6.8 last_k jac = 0.719", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.last_k.jaccard.mean", 0.719, 0.001),
    ("6.8 first_k jac = 0.067", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.first_k.jaccard.mean", 0.067, 0.001),
    # --- 6.11 position-residualized Future-KL (results/residualized_importance.json) ---
    ("6.11 residual share = 0.111", FULL, "residualized_importance.json", "a_x2_h2o_residualized.resid_share.mean", 0.111, 0.001),
    ("6.11 h2o partial = 0.054", FULL, "residualized_importance.json", "a_x2_h2o_residualized.partial_h2o_given_pos.mean", 0.054, 0.001),
    ("6.11 h2o partial lo = 0.018", FULL, "residualized_importance.json", "a_x2_h2o_residualized.partial_h2o_given_pos.lo", 0.018, 0.001),
    ("6.11 h2o partial hi = 0.090", FULL, "residualized_importance.json", "a_x2_h2o_residualized.partial_h2o_given_pos.hi", 0.090, 0.001),
    ("6.11 recv_all = +0.077", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.attn/recv_all.mean", 0.077, 0.001),
    ("6.11 head_var = +0.073", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.attn/head_var.mean", 0.073, 0.001),
    ("6.11 h2o surrogate partial = 0.058", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.attn/h2o.mean", 0.058, 0.001),
    ("6.11 cos_last = +0.051", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.model/cos_last.mean", 0.051, 0.001),
    ("6.11 win = +0.051", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.attn/win.mean", 0.051, 0.001),
    ("6.11 attn/ent = -0.053", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.attn/ent.mean", -0.053, 0.001),
    ("6.11 random floor = 0.014", FULL, "residualized_importance.json", "b_surrogate_content.partial_vs_importance_control_position.random.mean", 0.014, 0.001),
    ("6.11 linear-no-pos resid = 0.056", FULL, "residualized_importance.json", "b_surrogate_content.linear_no_position_features.rho_vs_residualized_imp.mean", 0.056, 0.001),
    # --- 6.12 single-member judge audit (results/group_judge_stored.json) ---
    ("6.12 gemma rank-rho = 0.411", FULL, "group_judge_stored.json", "[google/gemma-3-4b-pt].rho_method_rankings", 0.411, 0.001),
    ("6.12 qwen rank-rho = -0.137", FULL, "group_judge_stored.json", "[Qwen/Qwen2.5-3B-Instruct].rho_method_rankings", -0.137, 0.001),
    ("6.12 hermes rank-rho = 0.069", FULL, "group_judge_stored.json", "[NousResearch/Hermes-3-Llama-3.1-8B].rho_method_rankings", 0.069, 0.001),
    ("6.12 gemma mmr shift = -1", FULL, "group_judge_stored.json", "[google/gemma-3-4b-pt].highlight.mmr_greedy.shift", -1, None),
    ("6.12 gemma h2o shift = 8", FULL, "group_judge_stored.json", "[google/gemma-3-4b-pt].highlight.h2o.shift", 8, None),
    ("6.12 gemma random shift = -12", FULL, "group_judge_stored.json", "[google/gemma-3-4b-pt].highlight.random.shift", -12, None),
    ("6.12 e3 needle percentile = 0.647", FULL, "group_judge_stored.json", "_e3_stored.needle_imp_percentile_mean", 0.647, 0.001),
    ("6.12 e3 judge kept = 2", FULL, "group_judge_stored.json", "_e3_stored.judge_kept_needles", 2, None),
    ("6.12 e3 needles = 12", FULL, "group_judge_stored.json", "_e3_stored.n_needle_tokens", 12, None),
    ("6.12 e3 mmr rho = -0.429", FULL, "group_judge_stored.json", "_e3_stored.rho_vs_judge.mmr_greedy", -0.429, 0.001),
    ("6.13 gemma full rho = 0.411", FULL, "method_identity_audit.json", "[google/gemma-3-4b-pt].judge_damage_rank_rho.full_scored", 0.411, 0.001),
    ("6.13 gemma minus-both rho = 0.495", FULL, "method_identity_audit.json", "[google/gemma-3-4b-pt].judge_damage_rank_rho.distinct_minus_layer_split_and_proxies", 0.495, 0.001),
    ("6.13 gemma minus-layer rho = 0.462", FULL, "method_identity_audit.json", "[google/gemma-3-4b-pt].judge_damage_rank_rho.distinct_minus_layer_split", 0.462, 0.001),
    ("6.13 gemma minus-proxy rho = 0.488", FULL, "method_identity_audit.json", "[google/gemma-3-4b-pt].judge_damage_rank_rho.distinct_minus_proxies", 0.488, 0.001),
    ("6.13 qwen full rho = -0.137", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].judge_damage_rank_rho.full_scored", -0.137, 0.001),
    ("6.13 qwen distinct rho = -0.101", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].judge_damage_rank_rho.distinct_scored", -0.101, 0.001),
    ("6.13 qwen minus-layer rho = -0.033", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].judge_damage_rank_rho.distinct_minus_layer_split", -0.033, 0.001),
    ("6.13 qwen minus-both rho = 0.027", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].judge_damage_rank_rho.distinct_minus_layer_split_and_proxies", 0.027, 0.001),
    ("6.13 hermes full rho = 0.069", FULL, "method_identity_audit.json", "[NousResearch/Hermes-3-Llama-3.1-8B].judge_damage_rank_rho.full_scored", 0.069, 0.001),
    ("6.13 hermes minus-both rho = 0.084", FULL, "method_identity_audit.json", "[NousResearch/Hermes-3-Llama-3.1-8B].judge_damage_rank_rho.distinct_minus_layer_split_and_proxies", 0.084, 0.001),
    ("6.13 qwen distinct = 23", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].n_distinct", 23, None),
    ("6.13 hermes distinct = 24", FULL, "method_identity_audit.json", "[NousResearch/Hermes-3-Llama-3.1-8B].n_distinct", 24, None),
    ("6.13 gemma distinct = 25", FULL, "method_identity_audit.json", "[google/gemma-3-4b-pt].n_distinct", 25, None),
    ("6.13 qwen dup groups = 2", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].exact_duplicate_groups", 2, None),
    ("6.13 qwen effective = 14", FULL, "method_identity_audit.json", "[Qwen/Qwen2.5-3B-Instruct].n_effective_stored", 14, None),
    # --- 2.6 systematic review (results/systematic_review.json) ---
    ("2.6 review queries = 18", FULL, "systematic_review.json", "funnel.queries", 18, None),
    ("2.6 review corpus = 21", FULL, "systematic_review.json", "funnel.primary_corpus", 21, None),
    ("2.6 review seeds verified = 14", FULL, "systematic_review.json", "funnel.seed_title_verified", 14, None),
    ("2.6 review seeds total = 14", FULL, "systematic_review.json", "funnel.seed_total_arxiv", 14, None),
    ("2.6 review corpus list = 21", FULL, "systematic_review.json", "corpus", 21, None),
    ("2.6 review screened records = 512", FULL, "systematic_review.json", "screened_records", 512, None),
]


def main() -> int:
    fails = []
    rows = []
    for label, base, step, path, expected, tol in CLAIMS:
        try:
            raw = get(load(base, step), path)
            if isinstance(raw, list):
                raw = len(raw)  # list-valued path asserts its length
        except Exception as exc:  # noqa: BLE001
            fails.append(f"{label}: cannot read {path} ({exc})")
            rows.append({"claim": label, "raw": None, "thesis": expected, "ok": False})
            continue
        ok = (raw == expected) if tol is None else (abs(raw - expected) <= tol)
        mark = "ok  " if ok else "FAIL"
        shown = round(raw, 4) if isinstance(raw, float) else raw
        print(f"[{mark}] {label:42s} raw = {shown}")
        rows.append({"claim": label, "raw": raw, "thesis": expected, "ok": ok})
        if not ok:
            fails.append(f"{label}: raw={raw} vs thesis={expected}")
    print(f"\n{len(CLAIMS) - len(fails)}/{len(CLAIMS)} claims match the raw snapshots.")
    out = ROOT / "results" / "thesis_numbers_audit.json"
    out.write_text(
        json.dumps({"n_claims": len(CLAIMS), "n_fail": len(fails), "rows": rows},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {out.relative_to(ROOT)}")
    if fails:
        print("MISMATCHES:")
        for f in fails:
            print(" -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
