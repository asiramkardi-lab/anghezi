"""Audit the thesis headline numbers against the raw experiment snapshots.

Every claim below is one printed in رساله_نهایی.md / خلاصه_نتایج.md, paired with
the exact JSON path inside results/experiments_full_20261120 (and the right-trunc
snapshot). Run:

    python3 tools/thesis_numbers_audit.py

Exit code 0 means every thesis number matches the raw data within tolerance.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "experiments_full_20261120"
RIGHT = ROOT / "results" / "experiments_full_right_20261121"
SUITEV2 = ROOT / "results" / "experiments_suitev2"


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
        if ch == "[":  # bracketed literal key, or a list index when it is a number
            if token:
                cur = cur[token]
                token = ""
            j = path.index("]", i)
            key = path[i + 1: j]
            cur = cur[int(key)] if key.isdigit() else cur[key]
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
    # بند 6.12: جدولِ مقایسهٔ طرح‌هایِ مداخله (علتِ بی‌اعتبارشدنِ اجرایِ نخستِ group_judge)
    ("X6 rho remove~pos = 0.951", FULL, "x6", "overall.rho_remove__pos.mean", 0.951, 0.001),
    ("X6 rho remove~pos lo = 0.914", FULL, "x6", "overall.rho_remove__pos.lo", 0.914, 0.001),
    ("X6 rho remove~pos hi = 0.978", FULL, "x6", "overall.rho_remove__pos.hi", 0.978, 0.001),
    ("X6 rho evict~pos = 0.221", FULL, "x6", "overall.rho_evict__pos.mean", 0.221, 0.001),
    ("X6 rho evict~pos lo = 0.006", FULL, "x6", "overall.rho_evict__pos.lo", 0.006, 0.001),
    ("X6 rho evict~pos hi = 0.427", FULL, "x6", "overall.rho_evict__pos.hi", 0.427, 0.001),
    ("X6 rho zero~pos = 0.308", FULL, "x6", "overall.rho_zero__pos.mean", 0.308, 0.001),
    ("X6 rho zero~pos lo = 0.013", FULL, "x6", "overall.rho_zero__pos.lo", 0.013, 0.001),
    ("X6 rho zero~pos hi = 0.532", FULL, "x6", "overall.rho_zero__pos.hi", 0.532, 0.001),
    ("first group-judge run rho(recency,imp1) = +0.108", FULL, "group_judge_gpu.json",
     "summary.rho_recency_vs_imp1.mean", 0.108, 0.001),
    ("first group-judge run lo = -0.030", FULL, "group_judge_gpu.json",
     "summary.rho_recency_vs_imp1.lo", -0.030, 0.001),
    ("first group-judge run hi = +0.233", FULL, "group_judge_gpu.json",
     "summary.rho_recency_vs_imp1.hi", 0.233, 0.001),
    ("first group-judge run n = 19", FULL, "group_judge_gpu.json", "summary.rho_recency_vs_imp1.n", 19, None),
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
    # جدول 7.4 (یکدست، ۵۶ متن): هفت سطرِ رسمی + سه سطرِ عصبیِ بازمهم‌خوانی‌شده
    ("7.4 recency recall = 0.885", FULL, "surrogate", "rebuilt.models.recency(+position).recall_at_k", 0.885, 0.001),
    ("7.4 recency lo = 0.944", FULL, "surrogate", "rebuilt.models.recency(+position).spearman.lo", 0.944, 0.001),
    ("7.4 recency hi = 0.964", FULL, "surrogate", "rebuilt.models.recency(+position).spearman.hi", 0.964, 0.001),
    ("7.4 h2o = -0.650", FULL, "surrogate", "rebuilt.models.attn/h2o (raw).spearman.mean", -0.650, 0.001),
    ("7.4 h2o recall = 0.016", FULL, "surrogate", "rebuilt.models.attn/h2o (raw).recall_at_k", 0.016, 0.001),
    ("7.4 linear-nopos = 0.511", FULL, "surrogate", "rebuilt.models.linear: no position features.spearman.mean", 0.511, 0.001),
    ("7.4 linear-nopos recall = 0.607", FULL, "surrogate", "rebuilt.models.linear: no position features.recall_at_k", 0.607, 0.001),
    ("7.4 linear-nopos-noattn = 0.062", FULL, "surrogate",
     "rebuilt.models.linear: no position, no attention.spearman.mean", 0.062, 0.001),
    ("7.4 linear-nopos-noattn recall = 0.226", FULL, "surrogate",
     "rebuilt.models.linear: no position, no attention.recall_at_k", 0.226, 0.001),
    ("7.4 gbm-all = 0.872", FULL, "surrogate", "rebuilt.models.gbm: all features.spearman.mean", 0.872, 0.001),
    ("7.4 gbm-all recall = 0.735", FULL, "surrogate", "rebuilt.models.gbm: all features.recall_at_k", 0.735, 0.001),
    ("7.4 gbm-nopos = 0.858", FULL, "surrogate", "rebuilt.models.gbm: no position features.spearman.mean", 0.858, 0.001),
    ("7.4 gbm-nopos recall = 0.741", FULL, "surrogate", "rebuilt.models.gbm: no position features.recall_at_k", 0.741, 0.001),
    ("7.4 n_prompts = 56", FULL, "surrogate", "rebuilt.n_prompts", 56, None),
    ("7.4 dataset id", FULL, "surrogate", "rebuilt_dataset_id", "03bec3175f", None),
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
    # بند 6.3/6.4 (بازبین 25 نوامبر): شمارشِ وارونه و مقایسه‌هایِ last_k روی پایگاهِ واحد
    ("6.3 seed11 duet rho = -0.465", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.duet.spearman.mean", -0.465, 0.001),
    ("6.3 seed11 duet lo = -0.555", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.duet.spearman.lo", -0.555, 0.001),
    ("6.3 seed11 duet hi = -0.362", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.duet.spearman.hi", -0.362, 0.001),
    ("6.4 seed11 last_k dNLL = 1.178", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.last_k.delta_nll.mean", 1.178, 0.001),
    ("6.8 last_k jac = 0.719", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.last_k.jaccard.mean", 0.719, 0.001),
    ("6.8 first_k jac = 0.067", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.first_k.jaccard.mean", 0.067, 0.001),
    # --- بند ۴۷ / 8.3(ج): ریشه‌یابی جابه‌جایی مقیاس ΔNLL (results/dnll_scale_drift_diag.json) ---
    ("band47 common valid items = 6", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.items.common_valid", 6, None),
    ("band47 last_k gap = 0.931", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.kitagawa.last_k.gap_ref_minus_uni", 0.931, 0.001),
    ("band47 last_k composition = 0.125", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.kitagawa.last_k.composition_effect", 0.125, 0.001),
    ("band47 h2o gap = 1.258", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.kitagawa.h2o.gap_ref_minus_uni", 1.258, 0.001),
    ("band47 random gap = 0.012", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.kitagawa.random.gap_ref_minus_uni", 0.012, 0.001),
    ("band47 ref N mean = 384", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.N_dist_ref.mean", 384.0, 0.01),
    ("band47 uni N min = 46", FULL, "dnll_scale_drift_diag.json", "models.gemma-3-4b-pt.N_dist_uni.min", 46, None),
    # --- بند 6.14: آزمون دقت وظیفه (results/task_accuracy.json) ---
    ("6.14 n_prompts = 16", FULL, "task_accuracy.json", "n_prompts", 16, None),
    ("6.14 n_solvable = 2", FULL, "task_accuracy.json", "n_solvable", 2, None),
    ("6.14 full_kv acc = 0.125", FULL, "task_accuracy.json", "baseline_full_kv_acc", 0.125, 0.001),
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
    # --- 6.12 group judge, valid run with remove semantics (results/group_judge_gpu_remove.json) ---
    ("6.12 group n_prompts = 17", FULL, "group_judge_gpu_remove.json", "n_prompts", 17, None),
    ("6.12 recency vs imp1 rho = 0.936", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_imp1.mean", 0.936, 0.001),
    ("6.12 recency vs imp1 lo = 0.906", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_imp1.lo", 0.906, 0.001),
    ("6.12 recency vs imp1 hi = 0.961", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_imp1.hi", 0.961, 0.001),
    ("6.12 recency vs imp1 n = 17", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_imp1.n", 17, None),
    ("6.12 additivity recent = 0.098", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_recent.mean", 0.098, 0.001),
    ("6.12 additivity recent lo = 0.062", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_recent.lo", 0.062, 0.001),
    ("6.12 additivity recent hi = 0.139", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_recent.hi", 0.139, 0.001),
    ("6.12 additivity random = 0.186", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_random.mean", 0.186, 0.001),
    ("6.12 additivity random lo = 0.134", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_random.lo", 0.134, 0.001),
    ("6.12 additivity random hi = 0.244", FULL, "group_judge_gpu_remove.json", "summary.additivity_ratio_random.hi", 0.244, 0.001),
    ("6.12 imp1 vs shapley = 0.643", FULL, "group_judge_gpu_remove.json", "summary.rho_imp1_vs_shapley.mean", 0.643, 0.001),
    ("6.12 imp1 vs shapley lo = 0.538", FULL, "group_judge_gpu_remove.json", "summary.rho_imp1_vs_shapley.lo", 0.538, 0.001),
    ("6.12 imp1 vs shapley hi = 0.748", FULL, "group_judge_gpu_remove.json", "summary.rho_imp1_vs_shapley.hi", 0.748, 0.001),
    ("6.12 imp1 vs shapley n = 7", FULL, "group_judge_gpu_remove.json", "summary.rho_imp1_vs_shapley.n", 7, None),
    ("6.12 recency vs shapley = 0.612", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_shapley.mean", 0.612, 0.001),
    ("6.12 recency vs shapley lo = 0.496", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_shapley.lo", 0.496, 0.001),
    ("6.12 recency vs shapley hi = 0.716", FULL, "group_judge_gpu_remove.json", "summary.rho_recency_vs_shapley.hi", 0.716, 0.001),
    ("6.12 h2o vs imp1 = -0.664", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_imp1.mean", -0.664, 0.001),
    ("6.12 h2o vs imp1 lo = -0.698", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_imp1.lo", -0.698, 0.001),
    ("6.12 h2o vs imp1 hi = -0.630", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_imp1.hi", -0.630, 0.001),
    ("6.12 h2o vs shapley = -0.398", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_shapley.mean", -0.398, 0.001),
    ("6.12 h2o vs shapley lo = -0.480", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_shapley.lo", -0.480, 0.001),
    ("6.12 h2o vs shapley hi = -0.258", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_shapley.hi", -0.258, 0.001),
    ("6.12 h2o vs shapley n = 3", FULL, "group_judge_gpu_remove.json", "summary.rho_h2o_vs_shapley.n", 3, None),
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
    ("2.6 review queries = 20", FULL, "systematic_review.json", "funnel.queries", 20, None),
    ("2.6 review corpus = 21", FULL, "systematic_review.json", "funnel.primary_corpus", 21, None),
    ("2.6 review seeds verified = 14", FULL, "systematic_review.json", "funnel.seed_title_verified", 14, None),
    ("2.6 review seeds total = 14", FULL, "systematic_review.json", "funnel.seed_total_arxiv", 14, None),
    ("2.6 review corpus list = 21", FULL, "systematic_review.json", "corpus", 21, None),
    ("2.6 review screened records = 1146", FULL, "systematic_review.json", "screened_records", 1146, None),
    ("2.6 review arxiv queries ok = 20", FULL, "systematic_review.json", "funnel.per_source_ok.arxiv", 20, None),
    ("2.6 review s2 queries ok = 4", FULL, "systematic_review.json", "funnel.per_source_ok.s2", 4, None),
    # --- 6.15 native per-layer/head mask probe (results/native_mask_probe.json) ---
    ("6.15 native probe prompts = 10", FULL, "native_mask_probe.json", "n_prompts", 10, None),
    ("6.15 native probe methods = 7", FULL, "native_mask_probe.json", "methods", 7, None),
    ("6.15 native probe min_n = 128", FULL, "native_mask_probe.json", "min_n", 128, None),
    ("6.15 native snapkv token median = -0.002", FULL, "native_mask_probe.json", "summary.snapkv.median", -0.0016, 0.0005),
    ("6.15 native duo token median = -0.227", FULL, "native_mask_probe.json", "summary.duo_attention.median", -0.2267, 0.0005),
    ("6.15 native fastgen head median = +0.035", FULL, "native_mask_probe.json", "summary.fastgen.median_head", 0.035137, 0.0005),
    # --- 6.5 recomputed on the unified matrix (v4.3) ---
    ("6.5 gemma fastgen rho = 0.554", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.fastgen.spearman.mean", 0.554, 0.001),
    ("6.5 gemma lukv rho = 0.554", FULL, "matrix", "per_model.google/gemma-3-4b-pt.methods.lukv.spearman.mean", 0.554, 0.001),
    ("6.5 qwen streaming rho = 0.555", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].methods.streaming_llm.spearman.mean", 0.555, 0.001),
    ("6.5 qwen fastgen rho = 0.550", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].methods.fastgen.spearman.mean", 0.550, 0.001),
    ("6.5 qwen lukv rho = 0.426", FULL, "matrix", "per_model.[Qwen/Qwen2.5-3B-Instruct].methods.lukv.spearman.mean", 0.426, 0.001),
    ("6.5 hermes fastgen rho = 0.539", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].methods.fastgen.spearman.mean", 0.539, 0.001),
    ("6.5 hermes streaming rho = 0.537", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].methods.streaming_llm.spearman.mean", 0.537, 0.001),
    ("6.5 hermes lukv rho = 0.443", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].methods.lukv.spearman.mean", 0.443, 0.001),
    ("6.5 hermes n_items = 48", FULL, "matrix", "per_model.[NousResearch/Hermes-3-Llama-3.1-8B].n_items", 48, None),
    # --- 9.2 row 7 / table_confidence (v4.3) ---
    ("table_confidence F3 tests = 42", FULL, "table_confidence.json", "F3_short_sanity.n_tests_holm", 42, None),
    ("table_confidence F3 rows = 14", FULL, "table_confidence.json", "F3_short_sanity.rows", 14, None),
    ("table_confidence A3 rows = 4", FULL, "table_confidence.json", "A3_long_sanity.rows", 4, None),
    ("table_confidence G3 models = 3", FULL, "table_confidence.json", "G3_unified_matrix", 3, None),
    # --- 6.11 second model / longer horizon (results/reviewer1_summary.json) ---
    ("6.11 job 2 = qwen m32", FULL, "reviewer1_summary.json", "jobs[1].job", "x2_qwen_m32", None),
    ("6.11 qwen m32 r2_pos = 0.789", FULL, "reviewer1_summary.json", "jobs[1].r2_pos", 0.789, 0.001),
    ("6.11 qwen m32 content = 0.206", FULL, "reviewer1_summary.json", "jobs[1].content_share", 0.206, 0.001),
    ("6.11 job 3 = gemma m100", FULL, "reviewer1_summary.json", "jobs[2].job", "x2_gemma_m100", None),
    ("6.11 gemma m100 n = 27", FULL, "reviewer1_summary.json", "jobs[2].n_prompts", 27, None),
    ("6.11 gemma m100 r2_pos = 0.895", FULL, "reviewer1_summary.json", "jobs[2].r2_pos", 0.895, 0.001),
    ("6.11 gemma m100 content = 0.103", FULL, "reviewer1_summary.json", "jobs[2].content_share", 0.103, 0.001),
    ("6.11 qwen m100 r2_pos = 0.843", FULL, "reviewer1_summary.json", "jobs[3].r2_pos", 0.843, 0.001),
    ("6.11 qwen m100 content = 0.153", FULL, "reviewer1_summary.json", "jobs[3].content_share", 0.153, 0.001),
    ("6.11 qwen m64 r2_pos = 0.814", FULL, "reviewer1_summary.json", "jobs[4].r2_pos", 0.814, 0.001),
    ("6.11 qwen m64 content = 0.181", FULL, "reviewer1_summary.json", "jobs[4].content_share", 0.181, 0.001),
    # --- suite manifests (v4.3, بندهای ۴۰ و ۴۴ پیوست الف) ---
    ("suite v2 items = 83", FULL, "suite_manifests.json", "suite_v2.n_items", 83, None),
    ("suite v2 niah in window = 25/25", FULL, "suite_manifests.json", "suite_v2.gold_or_needle_in_window_by_category.synth_niah", "25/25", None),
    ("official suite niah in window = 18/25", FULL, "suite_manifests.json", "official_suite.gold_or_needle_in_window_by_category.synth_niah", "18/25", None),
    ("task suite relocated = 57", FULL, "suite_manifests.json", "task_suite.relocated", 57, None),
    ("task suite gold in window = 57/57", FULL, "suite_manifests.json", "task_suite.gold_in_384_window_after_relocation", "57/57", None),
    ("first taskacc run gold in window = 3/12", FULL, "suite_manifests.json", "first_taskacc_run_superseded.gold_in_384_window", "3/12", None),
    # --- 5.3 X3 rerun on the clean suite v2 (v4.3) ---
    ("5.3 v2 cap1024 strong rate = 0.625", SUITEV2, "x3", "strong_rate_by_cap.cap1024", 0.625, 0.001),
    ("5.3 v2 cap4000 strong rate = 0.625", SUITEV2, "x3", "strong_rate_by_cap.cap4000", 0.625, 0.001),
    ("5.3 v2 niah cap1024 m32 top = 0.827", SUITEV2, "x3", "cells.cap1024|m32|synth_niah.mean_top", 0.827, 0.001),
    ("5.3 v2 niah cap1024 m32 random = 0.406", SUITEV2, "x3", "cells.cap1024|m32|synth_niah.mean_random", 0.406, 0.001),
    ("5.3 v2 niah cap1024 m100 top = 0.263", SUITEV2, "x3", "cells.cap1024|m100|synth_niah.mean_top", 0.263, 0.001),
    ("5.3 v2 niah cap1024 m100 random = 0.140", SUITEV2, "x3", "cells.cap1024|m100|synth_niah.mean_random", 0.140, 0.001),
    ("5.3 v2 verdict unchanged", SUITEV2, "x3", "verdict", "inconsistency_not_explained_by_cap", None),
    ("5.3 v2 n cells = 16", SUITEV2, "x3", "n_cells", 16, None),
    # نکتة بند 5.3: کوششِ سومِ ۲۵ نوامبر (۱۸:۳۷→۲۳:۲۰، شرطِ ۲۰GB آزاد + expandable_segments) هر سه سلول را کامل کرد
    ("5.3 v2 kv m100 cap4000 n_ok = 8", SUITEV2, "x3", "cells.cap4000|m100|synth_kv.n_ok", 8, None),
    ("5.3 v2 niah m32 cap4000 n_ok = 8", SUITEV2, "x3", "cells.cap4000|m32|synth_niah.n_ok", 8, None),
    ("5.3 v2 niah m100 cap4000 n_ok = 8", SUITEV2, "x3", "cells.cap4000|m100|synth_niah.n_ok", 8, None),
    ("5.3 v2 all cells n_ok = 8", SUITEV2, "x3", "n_errors", 0, None),
    # --- 6.16 remove-vs-evict judge comparison (بازبین §۲٫۱، v4.3) ---
    ("6.16 common items = 43", FULL, "evict_matrix_compare.json", "protocol.n_common_items", 43, None),
    ("6.16 cross-method rho = 0.202", FULL, "evict_matrix_compare.json", "cross_method.spearman", 0.202, 0.001),
    ("6.16 cross-method ci lo = -0.327", FULL, "evict_matrix_compare.json", "cross_method.spearman_ci95_by_method_bootstrap[0]", -0.327, 0.001),
    ("6.16 cross-method ci hi = 0.591", FULL, "evict_matrix_compare.json", "cross_method.spearman_ci95_by_method_bootstrap[1]", 0.591, 0.001),
    ("6.16 kendall tau = 0.106", FULL, "evict_matrix_compare.json", "cross_method.kendall_tau", 0.106, 0.001),
    ("6.16 scored methods = 22", FULL, "evict_matrix_compare.json", "counts.n_methods_scored", 22, None),
    ("6.16 strong remove = 10", FULL, "evict_matrix_compare.json", "counts.n_strong_remove", 10, None),
    ("6.16 strong evict = 0", FULL, "evict_matrix_compare.json", "counts.n_strong_evict", 0, None),
    ("6.16 sign flips = 11", FULL, "evict_matrix_compare.json", "counts.n_sign_flips", 11, None),
    ("6.16 last_k claims kept = 9", FULL, "evict_matrix_compare.json", "counts.claims_kept", 9, None),
    ("6.16 last_k claims total = 24", FULL, "evict_matrix_compare.json", "counts.claims_total", 24, None),
    ("6.16 streaming_llm rho evict = 0.161", FULL, "evict_matrix_compare.json", "per_method.streaming_llm.rho_evict", 0.161, 0.001),
    ("6.16 streaming_llm rho evict lo = 0.105", FULL, "evict_matrix_compare.json", "analysis_evict.methods.streaming_llm.spearman.lo", 0.105, 0.001),
    ("6.16 streaming_llm rho evict hi = 0.211", FULL, "evict_matrix_compare.json", "analysis_evict.methods.streaming_llm.spearman.hi", 0.211, 0.001),
    ("6.16 h2o rho evict = 0.113", FULL, "evict_matrix_compare.json", "per_method.h2o.rho_evict", 0.113, 0.001),
    ("6.16 random rho evict = 0.015", FULL, "evict_matrix_compare.json", "per_method.random.rho_evict", 0.015, 0.001),
    # --- 6.17 neutral-token probe (بازبین §۲٫۲، v4.3) ---
    ("6.17 n ok = 13", FULL, "neutral_probe.json", "n_prompts_ok", 13, None),
    ("6.17 n errors = 3", FULL, "neutral_probe.json", "n_errors", 3, None),
    ("6.17 remove~pos mean = 0.918", FULL, "neutral_probe.json", "summary.rho_remove_vs_pos.mean", 0.918, 0.001),
    ("6.17 remove~pos lo = 0.864", FULL, "neutral_probe.json", "summary.rho_remove_vs_pos.lo", 0.864, 0.001),
    ("6.17 remove~pos hi = 0.955", FULL, "neutral_probe.json", "summary.rho_remove_vs_pos.hi", 0.955, 0.001),
    ("6.17 neutral~remove mean = 0.103", FULL, "neutral_probe.json", "summary.rho_neutral_vs_remove.mean", 0.103, 0.001),
    ("6.17 neutral~remove lo = -0.077", FULL, "neutral_probe.json", "summary.rho_neutral_vs_remove.lo", -0.077, 0.001),
    ("6.17 neutral~remove hi = 0.301", FULL, "neutral_probe.json", "summary.rho_neutral_vs_remove.hi", 0.301, 0.001),
    ("6.17 neutral~pos mean = 0.077", FULL, "neutral_probe.json", "summary.rho_neutral_vs_pos.mean", 0.077, 0.001),
    ("6.17 neutral~pos lo = -0.111", FULL, "neutral_probe.json", "summary.rho_neutral_vs_pos.lo", -0.111, 0.001),
    ("6.17 neutral~pos hi = 0.283", FULL, "neutral_probe.json", "summary.rho_neutral_vs_pos.hi", 0.283, 0.001),
    ("6.17 zero~remove mean = 0.231", FULL, "neutral_probe.json", "summary.rho_zero_vs_remove.mean", 0.231, 0.001),
    ("6.17 zero~remove lo = 0.038", FULL, "neutral_probe.json", "summary.rho_zero_vs_remove.lo", 0.038, 0.001),
    ("6.17 zero~remove hi = 0.427", FULL, "neutral_probe.json", "summary.rho_zero_vs_remove.hi", 0.427, 0.001),
    ("6.17 neutral~zero mean = 0.671", FULL, "neutral_probe.json", "summary.rho_neutral_vs_zero.mean", 0.671, 0.001),
    ("6.17 neutral~zero lo = 0.574", FULL, "neutral_probe.json", "summary.rho_neutral_vs_zero.lo", 0.574, 0.001),
    ("6.17 neutral~zero hi = 0.755", FULL, "neutral_probe.json", "summary.rho_neutral_vs_zero.hi", 0.755, 0.001),
    ("6.17 evict~remove mean = 0.153", FULL, "neutral_probe.json", "summary.rho_evict_vs_remove.mean", 0.153, 0.001),
    ("6.17 evict~remove lo = 0.006", FULL, "neutral_probe.json", "summary.rho_evict_vs_remove.lo", 0.006, 0.001),
    ("6.17 evict~remove hi = 0.318", FULL, "neutral_probe.json", "summary.rho_evict_vs_remove.hi", 0.318, 0.001),
    ("6.17 evict~pos mean = 0.122", FULL, "neutral_probe.json", "summary.rho_evict_vs_pos.mean", 0.122, 0.001),
    ("6.17 evict~pos lo = -0.018", FULL, "neutral_probe.json", "summary.rho_evict_vs_pos.lo", -0.018, 0.001),
    ("6.17 evict~pos hi = 0.285", FULL, "neutral_probe.json", "summary.rho_evict_vs_pos.hi", 0.285, 0.001),
    ("6.17 cat niah remove~pos = 0.886", FULL, "neutral_probe_by_category.json", "categories.synth_niah.rho_remove_vs_pos", 0.886, 0.001),
    ("6.17 cat mcq remove~pos = 0.965", FULL, "neutral_probe_by_category.json", "categories.mcq.rho_remove_vs_pos", 0.965, 0.001),
    ("6.17 cat synth_kv neutral~remove = -0.133", FULL, "neutral_probe_by_category.json", "categories.synth_kv.rho_neutral_vs_remove", -0.133, 0.001),
    ("6.17 cat math neutral~remove = 0.253", FULL, "neutral_probe_by_category.json", "categories.math_cot.rho_neutral_vs_remove", 0.253, 0.001),
    ("6.17 cat niah n = 6", FULL, "neutral_probe_by_category.json", "categories.synth_niah.n", 6, None),
    # --- بازآرایِ ماتریس با کدِ رفع‌شده (بستهٔ نهاییِ §۳٫۱، ۲۶ نوامبر) ---
    ("refresh n models = 3", FULL, "matrix_refresh_compare.json", "n_models_compared", 3, None),
    ("refresh gemma common items = 43", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.n_common_items", 43, None),
    ("refresh gemma fastgen rho new = -0.633", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.fastgen_headline.rho_new", -0.633, 0.001),
    ("refresh gemma fastgen lo = -0.656", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.fastgen_headline.rho_new_lo", -0.656, 0.001),
    ("refresh gemma fastgen hi = -0.609", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.fastgen_headline.rho_new_hi", -0.609, 0.001),
    ("refresh gemma fastgen dnll = 3.991", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.fastgen_headline.dnll_new", 3.991, 0.001),
    ("refresh qwen fastgen rho new = -0.476", FULL, "matrix_refresh_compare.json", "models.[Qwen2.5-3B-Instruct].fastgen_headline.rho_new", -0.476, 0.001),
    ("refresh qwen fastgen lo = -0.510", FULL, "matrix_refresh_compare.json", "models.[Qwen2.5-3B-Instruct].fastgen_headline.rho_new_lo", -0.510, 0.001),
    ("refresh qwen fastgen hi = -0.443", FULL, "matrix_refresh_compare.json", "models.[Qwen2.5-3B-Instruct].fastgen_headline.rho_new_hi", -0.443, 0.001),
    ("refresh qwen fastgen dnll = 3.396", FULL, "matrix_refresh_compare.json", "models.[Qwen2.5-3B-Instruct].fastgen_headline.dnll_new", 3.396, 0.001),
    ("refresh hermes fastgen rho new = -0.509", FULL, "matrix_refresh_compare.json", "models.[Hermes-3-Llama-3.1-8B].fastgen_headline.rho_new", -0.509, 0.001),
    ("refresh hermes fastgen lo = -0.550", FULL, "matrix_refresh_compare.json", "models.[Hermes-3-Llama-3.1-8B].fastgen_headline.rho_new_lo", -0.550, 0.001),
    ("refresh hermes fastgen hi = -0.462", FULL, "matrix_refresh_compare.json", "models.[Hermes-3-Llama-3.1-8B].fastgen_headline.rho_new_hi", -0.462, 0.001),
    ("refresh hermes fastgen dnll = 4.477", FULL, "matrix_refresh_compare.json", "models.[Hermes-3-Llama-3.1-8B].fastgen_headline.dnll_new", 4.477, 0.001),
    ("refresh gemma cross-rho ex fastgen = 0.9997", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.cross_method_spearman_old_new_ex_fastgen", 0.9997, 0.0005),
    ("refresh qwen cross-rho ex fastgen = 1.0", FULL, "matrix_refresh_compare.json", "models.[Qwen2.5-3B-Instruct].cross_method_spearman_old_new_ex_fastgen", 1.0, 0.0005),
    ("refresh hermes cross-rho ex fastgen = 1.0", FULL, "matrix_refresh_compare.json", "models.[Hermes-3-Llama-3.1-8B].cross_method_spearman_old_new_ex_fastgen", 1.0, 0.0005),
    ("refresh gemma max shift ex fastgen = 0.0001", FULL, "matrix_refresh_compare.json", "models.gemma-3-4b-pt.max_abs_rho_shift_ex_fastgen", 0.0001, 0.0005),
    # --- 7.4 neural refit on the official 56-text suite (بند ۴۵، v4.3) ---
    ("7.4 refit recency rho = 0.955", FULL, "surrogate_neural_refit.json", "recency.spearman.mean", 0.955, 0.001),
    ("7.4 refit recency recall = 0.885", FULL, "surrogate_neural_refit.json", "recency.recall_at_k", 0.885, 0.001),
    ("7.4 refit n prompts = 56", FULL, "surrogate_neural_refit.json", "n_prompts", 56, None),
    ("7.4 gru rho = 0.946", FULL, "surrogate_neural_refit.json", "models.gru.spearman.mean", 0.946, 0.001),
    ("7.4 gru ci lo = 0.934", FULL, "surrogate_neural_refit.json", "models.gru.spearman.lo", 0.934, 0.001),
    ("7.4 gru ci hi = 0.955", FULL, "surrogate_neural_refit.json", "models.gru.spearman.hi", 0.955, 0.001),
    ("7.4 gru recall = 0.870", FULL, "surrogate_neural_refit.json", "models.gru.recall_at_k", 0.87, 0.001),
    ("7.4 gru jaccard = 0.778", FULL, "surrogate_neural_refit.json", "models.gru.jaccard", 0.778, 0.001),
    ("7.4 gru beats recency = false", FULL, "surrogate_neural_refit.json", "models.gru.beats_recency_holm_005", False, None),
    ("7.4 mlp rho = 0.934", FULL, "surrogate_neural_refit.json", "models.mlp.spearman.mean", 0.934, 0.001),
    ("7.4 mlp ci lo = 0.922", FULL, "surrogate_neural_refit.json", "models.mlp.spearman.lo", 0.922, 0.001),
    ("7.4 mlp ci hi = 0.945", FULL, "surrogate_neural_refit.json", "models.mlp.spearman.hi", 0.945, 0.001),
    ("7.4 mlp recall = 0.837", FULL, "surrogate_neural_refit.json", "models.mlp.recall_at_k", 0.837, 0.001),
    ("7.4 mlp jaccard = 0.727", FULL, "surrogate_neural_refit.json", "models.mlp.jaccard", 0.727, 0.001),
    ("7.4 mlp beats recency = false", FULL, "surrogate_neural_refit.json", "models.mlp.beats_recency_holm_005", False, None),
    ("7.4 transformer rho = 0.928", FULL, "surrogate_neural_refit.json", "models.transformer.spearman.mean", 0.928, 0.001),
    ("7.4 transformer ci lo = 0.912", FULL, "surrogate_neural_refit.json", "models.transformer.spearman.lo", 0.912, 0.001),
    ("7.4 transformer ci hi = 0.940", FULL, "surrogate_neural_refit.json", "models.transformer.spearman.hi", 0.94, 0.001),
    ("7.4 transformer recall = 0.831", FULL, "surrogate_neural_refit.json", "models.transformer.recall_at_k", 0.831, 0.001),
    ("7.4 transformer jaccard = 0.718", FULL, "surrogate_neural_refit.json", "models.transformer.jaccard", 0.718, 0.001),
    ("7.4 transformer beats recency = false", FULL, "surrogate_neural_refit.json", "models.transformer.beats_recency_holm_005", False, None),
]

# --- بند 6.15 جدولِ رتبۀ نهایِ سه‌مدله (ماتریسِ رفع‌شده، ۲۶ نوامبر) ---
# Every rho/mean printed in the thesis ranking table is pinned here against
# results/matrix_refresh_ranking.json (generated by tools/matrix_refresh_ranking.py).
_RANK_SRC = json.loads((ROOT / "results" / "matrix_refresh_ranking.json").read_text(encoding="utf-8"))
_RANK_MODELS = ["gemma-3-4b-pt", "Qwen2.5-3B-Instruct", "Hermes-3-Llama-3.1-8B"]
CLAIMS.append(("ranking table n rows = 25", FULL, "matrix_refresh_ranking.json", "n_rows", 25, None))
for _r in _RANK_SRC["rows"]:
    _i = _r["rank"] - 1
    for _mk in _RANK_MODELS:
        _v = _r["rho"][_mk]
        if _v is None:
            continue
        CLAIMS.append((f"rank{_r['rank']:02d} {_r['method']} {_mk[:6]} rho = {_v:+.3f}", FULL,
                       "matrix_refresh_ranking.json", f"rows.[{_i}].rho.[{_mk}]", _v, 0.0005))
    if _r["mean"] is not None:
        CLAIMS.append((f"rank{_r['rank']:02d} {_r['method']} mean = {_r['mean']:+.3f}", FULL,
                       "matrix_refresh_ranking.json", f"rows.[{_i}].mean", _r["mean"], 0.0005))

# --- دورِ هفتمِ بازبین (۲۶ نوامبر): اعدادِ افشایِ جدولِ رتبه در بند 6.15 ---
CLAIMS += [
    ("refresh h2o dnll gemma post = 1.077", FULL, "matrix_refresh_compare.json",
     "models.gemma-3-4b-pt.per_method.h2o.dnll_new", 1.077, 0.001),
    ("refresh fastgen jaccard gemma = 0.075", FULL, "matrix_refresh_compare.json",
     "models.gemma-3-4b-pt.per_method.fastgen.jaccard_new", 0.075, 0.001),
    ("refresh h2o jaccard gemma = 0.437", FULL, "matrix_refresh_compare.json",
     "models.gemma-3-4b-pt.per_method.h2o.jaccard_new", 0.437, 0.001),
]

# --- دورِ هشتمِ بازبین (۲۶ نوامبر): بشمارشِ گروه وارونه با کدِ رفع‌شده ---
_RECOUNT = "inverted_group_recount.json"
CLAIMS += [
    ("recount gemma n_published = 7", FULL, _RECOUNT,
     "models.gemma-3-4b-pt.n_published", 7, 0),
    ("recount gemma fastgen rho = -0.6327", FULL, _RECOUNT,
     "models.gemma-3-4b-pt.focus.fastgen.rho", -0.6327, 0.0001),
    ("recount gemma fastgen recall@k = 0.0195", FULL, _RECOUNT,
     "models.gemma-3-4b-pt.focus.fastgen.recall_at_k", 0.0195, 0.0001),
    ("recount gemma duet rho = -0.4651", FULL, _RECOUNT,
     "models.gemma-3-4b-pt.focus.duet.rho", -0.4651, 0.0001),
    ("recount gemma duet recall@k = 0.0701", FULL, _RECOUNT,
     "models.gemma-3-4b-pt.focus.duet.recall_at_k", 0.0701, 0.0001),
    ("recount qwen n_inverted = 0", FULL, _RECOUNT,
     "models.[Qwen2.5-3B-Instruct].n_inverted", 0, 0),
    ("recount hermes n_inverted = 0", FULL, _RECOUNT,
     "models.[Hermes-3-Llama-3.1-8B].n_inverted", 0, 0),
]

# --- دورِ نهمِ بازبین (۲۶ نوامبر): استقلالِ بازآراشده (هم‌رفتاریِ رتبه‌ایِ fastgen~h2o) ---
_IDREF = "method_identity_refresh.json"
CLAIMS += [
    ("refresh identity effective gemma = 11", FULL, _IDREF,
     "models.[google/gemma-3-4b-pt].effective_independent_methods", 11, 0),
    ("refresh identity effective qwen = 11", FULL, _IDREF,
     "models.[Qwen/Qwen2.5-3B-Instruct].effective_independent_methods", 11, 0),
    ("refresh identity effective hermes = 11", FULL, _IDREF,
     "models.[NousResearch/Hermes-3-Llama-3.1-8B].effective_independent_methods", 11, 0),
]

# --- گامِ دهم (۲۶ نوامبر): کاوشِ خنثیِ ۴۶پرسشی (6.17، pass11) ---
_NP48 = "neutral_probe48.json"
CLAIMS += [
    ("probe48 n_ok = 46", FULL, _NP48, "n_prompts_ok", 46, 0),
    ("probe48 remove~pos = +0.932", FULL, _NP48, "summary.rho_remove_vs_pos.mean", 0.932, 0.001),
    ("probe48 neutral~remove = +0.125", FULL, _NP48, "summary.rho_neutral_vs_remove.mean", 0.125, 0.001),
    ("probe48 zero~remove = +0.188", FULL, _NP48, "summary.rho_zero_vs_remove.mean", 0.188, 0.001),
    ("probe48 evict~remove = +0.084", FULL, _NP48, "summary.rho_evict_vs_remove.mean", 0.084, 0.001),
    ("probe48 evict~pos = +0.067", FULL, _NP48, "summary.rho_evict_vs_pos.mean", 0.067, 0.001),
    ("probe48 neutral~zero = +0.708", FULL, _NP48, "summary.rho_neutral_vs_zero.mean", 0.708, 0.001),
    ("probe48 neutral~evict = +0.531", FULL, _NP48, "summary.rho_neutral_vs_evict.mean", 0.531, 0.001),
    ("probe48 zero~evict = +0.540", FULL, _NP48, "summary.rho_zero_vs_evict.mean", 0.540, 0.001),
    ("probe48 evict~remove lo = +0.011", FULL, _NP48, "summary.rho_evict_vs_remove.lo", 0.011, 0.001),
    ("probe48 neutral~evict hi = +0.581", FULL, _NP48, "summary.rho_neutral_vs_evict.hi", 0.581, 0.001),
]


# --- گامِ یازدهم (۳۰ نوامبر ۲۰۲۶): پین‌هایِ محافظت‌شده (نگهبانِ ماسک، f043b4a) ---
# این بلوک عددهایِ رسمیِ v4.5 (چکیده، 6.11، 6.16، 6.17، 9.2، کارنامۀ 10.4) را به
# فرآورده‌هایِ بازپخش‌شده گره می‌زند. پین‌هایِ کهنیِ بالاتر به‌عنوانِ دفترچۀ
# تاریخچه مانده‌اند: همان عددها در متن با برچسبِ «کهنی/بازنشسته» چاپ‌شدۀ‌اند.
G = ROOT / "results" / "experiments_guarded_20261129"
G1 = ROOT / "results" / "experiments_guarded_20261129_reviewer1"
_GNP = "neutral_probe48_g.json"
_GEV = "evict_matrix_compare_g.json"
_GRK = "matrix_refresh_ranking_g.json"
_GRC = "inverted_group_recount_g.json"
CLAIMS += [
    # X1ِ محافظت‌شده (کارنامۀ 10.4: batch1 0.854 / sdpa 0.820، noise_material بی‌تغییر)
    ("gX1 batch1 rho = 0.854", G, "x1", "comparisons.batch1.spearman.mean", 0.854, 0.001),
    ("gX1 sdpa rho = 0.820", G, "x1", "comparisons.sdpa.spearman.mean", 0.82, 0.001),
    ("gX1 verdict noise_material", G, "x1", "verdict", "noise_material", None),
    # X2ِ محافظت‌شده (پیکربندیِ مرجع Gemma m24 — بند 6.11 و چکیده)
    ("gX2 verdict content_matters", G, "x2", "verdict", "content_matters", None),
    ("gX2 n_prompts = 27", G, "x2", "n_prompts", 27, None),
    ("gX2 r2_pos = 0.090", G, "x2", "overall.r2_pos.mean", 0.09, 0.001),
    ("gX2 r2_pos lo = 0.045", G, "x2", "overall.r2_pos.lo", 0.045, 0.001),
    ("gX2 r2_pos hi = 0.147", G, "x2", "overall.r2_pos.hi", 0.147, 0.001),
    ("gX2 content = 0.513", G, "x2", "overall.content_share.mean", 0.513, 0.001),
    ("gX2 rho imp~pos = +0.068", G, "x2", "overall.rho_imp_pos.mean", 0.068, 0.001),
    ("gX2 rho imp~pos lo = -0.038", G, "x2", "overall.rho_imp_pos.lo", -0.038, 0.001),
    ("gX2 rho imp~pos hi = +0.180", G, "x2", "overall.rho_imp_pos.hi", 0.18, 0.001),
    ("gX2 r2_both = 0.487", G, "x2", "overall.r2_both.mean", 0.487, 0.001),
    ("gX2 r2_both lo = 0.421", G, "x2", "overall.r2_both.lo", 0.421, 0.001),
    ("gX2 r2_both hi = 0.558", G, "x2", "overall.r2_both.hi", 0.558, 0.001),
    ("gX2 h2o~imp = +0.149", G, "x2", "overall.rho_h2o_imp.mean", 0.149, 0.001),
    # X6ِ محافظت‌شده (کارنامه: remove~evict 0.882، حکم بی‌تغییر)
    ("gX6 remove~evict = 0.882", G, "x6", "overall.rho_remove__evict.mean", 0.882, 0.001),
    ("gX6 remove~pos = 0.134", G, "x6", "overall.rho_remove__pos.mean", 0.134, 0.001),
    ("gX6 verdict", G, "x6", "verdict", "sanity_holds_under_evict", None),
    # X9ِ محافظت‌شده (کارنامه: stable ← moderate)
    ("gX9 verdict moderate", G, "x9", "verdict", "moderate", None),
    ("gX9 rho_all = 0.688", G, "x9", "rho_all.mean", 0.688, 0.001),
    ("gX9 rho_nontrivial = 0.657", G, "x9", "rho_nontrivial.mean", 0.657, 0.001),
    ("gX9 lo = 0.551", G, "x9", "rho_nontrivial.lo", 0.551, 0.001),
    ("gX9 hi = 0.751", G, "x9", "rho_nontrivial.hi", 0.751, 0.001),
    # divِ محافظت‌شده (حکم بی‌تغییر)
    ("gdiv reverse_kl = 0.975", G, "div", "ranking_agreement_vs_kl.reverse_kl", 0.975, 0.001),
    ("gdiv jsd = 1.000", G, "div", "ranking_agreement_vs_kl.jsd", 1.0, 0.0005),
    ("gdiv verdict", G, "div", "verdict", "robust_to_divergence", None),
    # 6.11ِ محافظت‌شده — ردیف‌هایِ pass13 (Gemma m100، Qwen m32/m64/m100)
    ("g6.11 gemma m100 n = 27", G1, "x2_gemma_m100/x2", "n_prompts", 27, None),
    ("g6.11 gemma m100 r2_pos = 0.107", G1, "x2_gemma_m100/x2", "overall.r2_pos.mean", 0.107, 0.001),
    ("g6.11 gemma m100 r2_pos lo = 0.054", G1, "x2_gemma_m100/x2", "overall.r2_pos.lo", 0.054, 0.001),
    ("g6.11 gemma m100 r2_pos hi = 0.169", G1, "x2_gemma_m100/x2", "overall.r2_pos.hi", 0.169, 0.001),
    ("g6.11 gemma m100 content = 0.488", G1, "x2_gemma_m100/x2", "overall.content_share.mean", 0.488, 0.001),
    ("g6.11 gemma m100 rho = +0.161", G1, "x2_gemma_m100/x2", "overall.rho_imp_pos.mean", 0.161, 0.001),
    ("g6.11 gemma m100 rho lo = +0.052", G1, "x2_gemma_m100/x2", "overall.rho_imp_pos.lo", 0.052, 0.001),
    ("g6.11 gemma m100 rho hi = +0.266", G1, "x2_gemma_m100/x2", "overall.rho_imp_pos.hi", 0.266, 0.001),
    ("g6.11 qwen m32 n = 30", G1, "x2_qwen_m32/x2", "n_prompts", 30, None),
    ("g6.11 qwen m32 r2_pos = 0.094", G1, "x2_qwen_m32/x2", "overall.r2_pos.mean", 0.094, 0.001),
    ("g6.11 qwen m32 r2_pos lo = 0.055", G1, "x2_qwen_m32/x2", "overall.r2_pos.lo", 0.055, 0.001),
    ("g6.11 qwen m32 r2_pos hi = 0.138", G1, "x2_qwen_m32/x2", "overall.r2_pos.hi", 0.138, 0.001),
    ("g6.11 qwen m32 content = 0.557", G1, "x2_qwen_m32/x2", "overall.content_share.mean", 0.557, 0.001),
    ("g6.11 qwen m32 rho = +0.027", G1, "x2_qwen_m32/x2", "overall.rho_imp_pos.mean", 0.027, 0.001),
    ("g6.11 qwen m64 n = 30", G1, "x2_qwen_m64/x2", "n_prompts", 30, None),
    ("g6.11 qwen m64 r2_pos = 0.111", G1, "x2_qwen_m64/x2", "overall.r2_pos.mean", 0.111, 0.001),
    ("g6.11 qwen m64 r2_pos lo = 0.067", G1, "x2_qwen_m64/x2", "overall.r2_pos.lo", 0.067, 0.001),
    ("g6.11 qwen m64 r2_pos hi = 0.159", G1, "x2_qwen_m64/x2", "overall.r2_pos.hi", 0.159, 0.001),
    ("g6.11 qwen m64 content = 0.529", G1, "x2_qwen_m64/x2", "overall.content_share.mean", 0.529, 0.001),
    ("g6.11 qwen m64 rho = +0.032", G1, "x2_qwen_m64/x2", "overall.rho_imp_pos.mean", 0.032, 0.001),
    ("g6.11 qwen m100 n = 30", G1, "x2_qwen_m100/x2", "n_prompts", 30, None),
    ("g6.11 qwen m100 r2_pos = 0.115", G1, "x2_qwen_m100/x2", "overall.r2_pos.mean", 0.115, 0.001),
    ("g6.11 qwen m100 r2_pos lo = 0.070", G1, "x2_qwen_m100/x2", "overall.r2_pos.lo", 0.07, 0.001),
    ("g6.11 qwen m100 r2_pos hi = 0.165", G1, "x2_qwen_m100/x2", "overall.r2_pos.hi", 0.165, 0.001),
    ("g6.11 qwen m100 content = 0.515", G1, "x2_qwen_m100/x2", "overall.content_share.mean", 0.515, 0.001),
    ("g6.11 qwen m100 rho = +0.020", G1, "x2_qwen_m100/x2", "overall.rho_imp_pos.mean", 0.02, 0.001),
    # 6.16ِ محافظت‌شده (بند 1017: ρ 0.980 [0.910,0.999]، τ 0.911، صفر واژگونی، ۲۴/۲۴)
    ("g6.16 common items = 43", FULL, _GEV, "protocol.n_common_items", 43, None),
    ("g6.16 cross-method rho = 0.980", FULL, _GEV, "cross_method.spearman", 0.98, 0.001),
    ("g6.16 cross-method ci lo = 0.910", FULL, _GEV, "cross_method.spearman_ci95_by_method_bootstrap[0]", 0.91, 0.001),
    ("g6.16 cross-method ci hi = 0.999", FULL, _GEV, "cross_method.spearman_ci95_by_method_bootstrap[1]", 0.999, 0.001),
    ("g6.16 kendall tau = 0.911", FULL, _GEV, "cross_method.kendall_tau", 0.911, 0.001),
    ("g6.16 g scored methods = 22", FULL, _GEV, "counts.n_methods_scored", 22, None),
    ("g6.16 g strong remove = 0", FULL, _GEV, "counts.n_strong_remove", 0, None),
    ("g6.16 g sign flips = 0", FULL, _GEV, "counts.n_sign_flips", 0, None),
    ("g6.16 g last_k claims kept = 24", FULL, _GEV, "counts.claims_kept", 24, None),
    ("g6.16 g streaming rho remove = 0.169", FULL, _GEV, "per_method.streaming_llm.rho_remove", 0.169, 0.001),
    ("g6.16 g h2o rho remove = 0.124", FULL, _GEV, "per_method.h2o.rho_remove", 0.124, 0.001),
    ("g6.16 g random rho remove = 0.014", FULL, _GEV, "per_method.random.rho_remove", 0.014, 0.001),
    # 6.17ِ محافظت‌شده (جدولِ ۷ردیفۀ 46پرسشی)
    ("gprobe n_ok = 46", FULL, _GNP, "n_prompts_ok", 46, 0),
    ("gprobe remove~pos = +0.050", FULL, _GNP, "summary.rho_remove_vs_pos.mean", 0.05, 0.001),
    ("gprobe remove~pos lo = -0.019", FULL, _GNP, "summary.rho_remove_vs_pos.lo", -0.019, 0.001),
    ("gprobe remove~pos hi = +0.127", FULL, _GNP, "summary.rho_remove_vs_pos.hi", 0.127, 0.001),
    ("gprobe neutral~remove = +0.523", FULL, _GNP, "summary.rho_neutral_vs_remove.mean", 0.523, 0.001),
    ("gprobe zero~remove = +0.528", FULL, _GNP, "summary.rho_zero_vs_remove.mean", 0.528, 0.001),
    ("gprobe evict~remove = +0.883", FULL, _GNP, "summary.rho_evict_vs_remove.mean", 0.883, 0.001),
    ("gprobe evict~remove lo = +0.847", FULL, _GNP, "summary.rho_evict_vs_remove.lo", 0.847, 0.001),
    ("gprobe evict~remove hi = +0.917", FULL, _GNP, "summary.rho_evict_vs_remove.hi", 0.917, 0.001),
    ("gprobe evict~pos = +0.067", FULL, _GNP, "summary.rho_evict_vs_pos.mean", 0.067, 0.001),
    ("gprobe neutral~pos = +0.112", FULL, _GNP, "summary.rho_neutral_vs_pos.mean", 0.112, 0.001),
    ("gprobe neutral~zero = +0.708", FULL, _GNP, "summary.rho_neutral_vs_zero.mean", 0.708, 0.001),
    # رتبۀ نهاییِ سه‌مدلۀ محافظت‌شده (چکیده و بند «قابل دفاع»: صدر lukv 0.293)
    ("grank n_rows = 25", FULL, _GRK, "n_rows", 25, None),
    ("grank lukv mean = 0.293", FULL, _GRK, "rows.[0].mean", 0.293, 0.001),
    ("grank quest mean = 0.204", FULL, _GRK, "rows.[1].mean", 0.204, 0.001),
    ("grank sparq mean = 0.201", FULL, _GRK, "rows.[2].mean", 0.201, 0.001),
    ("grank mmr_greedy mean = 0.188", FULL, _GRK, "rows.[3].mean", 0.188, 0.001),
    ("grank streaming_llm mean = 0.136", FULL, _GRK, "rows.[8].mean", 0.136, 0.001),
    ("grank random mean = 0.020", FULL, _GRK, "rows.[18].mean", 0.02, 0.001),
    # بشمارشِ محافظت‌شدهٔ گروهِ وارونه (چکیده: صفر در هر سه مدل)
    ("grecount gemma inverted = 0", FULL, _GRC, "models.gemma-3-4b-pt.n_inverted", 0, 0),
    ("grecount qwen inverted = 0", FULL, _GRC, "models.[Qwen2.5-3B-Instruct].n_inverted", 0, 0),
    ("grecount hermes inverted = 0", FULL, _GRC, "models.[Hermes-3-Llama-3.1-8B].n_inverted", 0, 0),
]

# شمارشِ محافظت‌شدهٔ last_k در برابرِ ۲۰ روشِ منتشرشده (بند 6.4) + جدولِ رتبۀ 6.5
_GLK = "guarded_lastk_counts_g.json"
_GM = "matrix"  # results/experiments_guarded_20261129/matrix/result.json
_GEMMA, _QWEN, _HERM = "[google/gemma-3-4b-pt]", "[Qwen/Qwen2.5-3B-Instruct]", "[NousResearch/Hermes-3-Llama-3.1-8B]"
CLAIMS += [
    ("gcount gemma n_items = 44", FULL, _GLK, f"models.{_GEMMA}.n_items", 44, 0),
    ("gcount qwen n_items = 48", FULL, _GLK, f"models.{_QWEN}.n_items", 48, 0),
    ("gcount hermes n_items = 48", FULL, _GLK, f"models.{_HERM}.n_items", 48, 0),
    ("gcount gemma last_k jac = 0.259", FULL, _GLK, f"models.{_GEMMA}.last_k.jaccard", 0.259, 0.001),
    ("gcount gemma last_k dnll = 1.168", FULL, _GLK, f"models.{_GEMMA}.last_k.delta_nll", 1.168, 0.001),
    ("gcount gemma beats jac = 4", FULL, _GLK, f"models.{_GEMMA}.last_k_beats_published.jaccard", 4, 0),
    ("gcount gemma beats dnll = 7", FULL, _GLK, f"models.{_GEMMA}.last_k_beats_published.delta_nll", 7, 0),
    ("gcount qwen last_k jac = 0.234", FULL, _GLK, f"models.{_QWEN}.last_k.jaccard", 0.234, 0.001),
    ("gcount qwen last_k dnll = 2.557", FULL, _GLK, f"models.{_QWEN}.last_k.delta_nll", 2.557, 0.001),
    ("gcount qwen beats jac = 4", FULL, _GLK, f"models.{_QWEN}.last_k_beats_published.jaccard", 4, 0),
    ("gcount qwen beats dnll = 8", FULL, _GLK, f"models.{_QWEN}.last_k_beats_published.delta_nll", 8, 0),
    ("gcount hermes last_k jac = 0.265", FULL, _GLK, f"models.{_HERM}.last_k.jaccard", 0.265, 0.001),
    ("gcount hermes last_k dnll = 2.913", FULL, _GLK, f"models.{_HERM}.last_k.delta_nll", 2.913, 0.001),
    ("gcount hermes beats jac = 6", FULL, _GLK, f"models.{_HERM}.last_k_beats_published.jaccard", 6, 0),
    ("gcount hermes beats dnll = 9", FULL, _GLK, f"models.{_HERM}.last_k_beats_published.delta_nll", 9, 0),
    # جدول 6.5 (بخش کوتاهِ محافظت‌شده): سه ردیفِ نخستِ سه مدل + سقوط streaming_llm
    ("g6.5 gemma sparq = 0.335 [0.283, 0.386]", G, _GM, f"per_model.{_GEMMA}.methods.sparq.spearman.mean", 0.335, 0.001),
    ("g6.5 gemma sparq lo = 0.283", G, _GM, f"per_model.{_GEMMA}.methods.sparq.spearman.lo", 0.283, 0.001),
    ("g6.5 gemma sparq hi = 0.386", G, _GM, f"per_model.{_GEMMA}.methods.sparq.spearman.hi", 0.386, 0.001),
    ("g6.5 gemma lukv = 0.260 [0.216, 0.303]", G, _GM, f"per_model.{_GEMMA}.methods.lukv.spearman.mean", 0.260, 0.001),
    ("g6.5 gemma lukv lo = 0.216", G, _GM, f"per_model.{_GEMMA}.methods.lukv.spearman.lo", 0.216, 0.001),
    ("g6.5 gemma lukv hi = 0.303", G, _GM, f"per_model.{_GEMMA}.methods.lukv.spearman.hi", 0.303, 0.001),
    ("g6.5 gemma quest = 0.215 [0.160, 0.267]", G, _GM, f"per_model.{_GEMMA}.methods.quest.spearman.mean", 0.215, 0.001),
    ("g6.5 gemma quest lo = 0.160", G, _GM, f"per_model.{_GEMMA}.methods.quest.spearman.lo", 0.160, 0.001),
    ("g6.5 gemma quest hi = 0.267", G, _GM, f"per_model.{_GEMMA}.methods.quest.spearman.hi", 0.267, 0.001),
    ("g6.5 qwen lukv = 0.292 [0.236, 0.347]", G, _GM, f"per_model.{_QWEN}.methods.lukv.spearman.mean", 0.292, 0.001),
    ("g6.5 qwen lukv lo = 0.236", G, _GM, f"per_model.{_QWEN}.methods.lukv.spearman.lo", 0.236, 0.001),
    ("g6.5 qwen lukv hi = 0.347", G, _GM, f"per_model.{_QWEN}.methods.lukv.spearman.hi", 0.347, 0.001),
    ("g6.5 qwen h2o = 0.215 [0.158, 0.271]", G, _GM, f"per_model.{_QWEN}.methods.h2o.spearman.mean", 0.215, 0.001),
    ("g6.5 qwen h2o lo = 0.158", G, _GM, f"per_model.{_QWEN}.methods.h2o.spearman.lo", 0.158, 0.001),
    ("g6.5 qwen h2o hi = 0.271", G, _GM, f"per_model.{_QWEN}.methods.h2o.spearman.hi", 0.271, 0.001),
    ("g6.5 qwen quest = 0.199 [0.152, 0.246]", G, _GM, f"per_model.{_QWEN}.methods.quest.spearman.mean", 0.199, 0.001),
    ("g6.5 qwen quest lo = 0.152", G, _GM, f"per_model.{_QWEN}.methods.quest.spearman.lo", 0.152, 0.001),
    ("g6.5 qwen quest hi = 0.246", G, _GM, f"per_model.{_QWEN}.methods.quest.spearman.hi", 0.246, 0.001),
    ("g6.5 hermes lukv = 0.326 [0.261, 0.388]", G, _GM, f"per_model.{_HERM}.methods.lukv.spearman.mean", 0.326, 0.001),
    ("g6.5 hermes lukv lo = 0.261", G, _GM, f"per_model.{_HERM}.methods.lukv.spearman.lo", 0.261, 0.001),
    ("g6.5 hermes lukv hi = 0.388", G, _GM, f"per_model.{_HERM}.methods.lukv.spearman.hi", 0.388, 0.001),
    ("g6.5 hermes quest = 0.188 [0.137, 0.239]", G, _GM, f"per_model.{_HERM}.methods.quest.spearman.mean", 0.188, 0.001),
    ("g6.5 hermes quest lo = 0.137", G, _GM, f"per_model.{_HERM}.methods.quest.spearman.lo", 0.137, 0.001),
    ("g6.5 hermes quest hi = 0.239", G, _GM, f"per_model.{_HERM}.methods.quest.spearman.hi", 0.239, 0.001),
    ("g6.5 hermes h2o = 0.178 [0.116, 0.241]", G, _GM, f"per_model.{_HERM}.methods.h2o.spearman.mean", 0.178, 0.001),
    ("g6.5 hermes h2o lo = 0.116", G, _GM, f"per_model.{_HERM}.methods.h2o.spearman.lo", 0.116, 0.001),
    ("g6.5 hermes h2o hi = 0.241", G, _GM, f"per_model.{_HERM}.methods.h2o.spearman.hi", 0.241, 0.001),
    ("g6.5 streaming gemma = 0.174", G, _GM, f"per_model.{_GEMMA}.methods.streaming_llm.spearman.mean", 0.174, 0.001),
    ("g6.5 streaming qwen = 0.091", G, _GM, f"per_model.{_QWEN}.methods.streaming_llm.spearman.mean", 0.091, 0.001),
    ("g6.5 streaming hermes = 0.147", G, _GM, f"per_model.{_HERM}.methods.streaming_llm.spearman.mean", 0.147, 0.001),
    ("g6.5 mmr gemma = 0.141", G, _GM, f"per_model.{_GEMMA}.methods.mmr_greedy.spearman.mean", 0.141, 0.001),
    ("g6.5 mmr qwen = 0.226", G, _GM, f"per_model.{_QWEN}.methods.mmr_greedy.spearman.mean", 0.226, 0.001),
    ("g6.5 mmr hermes = 0.199", G, _GM, f"per_model.{_HERM}.methods.mmr_greedy.spearman.mean", 0.199, 0.001),
]

# ارجاعِ متنِ رساله به فرآورده‌هایِ محافظت‌شده باید در سند بماند
_GUARD_CITED = ["results/evict_matrix_compare_g.json", "results/neutral_probe48_g.json",
                "results/experiments_guarded_20261129", "results/guarded_lastk_counts_g.json",
                "results/inverted_group_recount_g.json", "results/matrix_refresh_ranking_g.json"]


THESIS = ROOT / "رساله_نهایی.md"
AUDIT_LOG = ROOT / "DOCS_AUDIT.md"


def text_checks() -> list[tuple[str, bool, str]]:
    """Consistency checks that compare the thesis prose against its own tables.

    These guard the failure mode the reviewers caught on 25 Nov: a sentence in
    one section disagreeing with the table or appendix it cites.
    """
    out: list[tuple[str, bool, str]] = []
    if not THESIS.is_file():
        return [("thesis file present", False, str(THESIS))]
    text = THESIS.read_text(encoding="utf-8")

    def has(needle: str, label: str) -> None:
        out.append((label, needle in text, needle[:60]))

    # بند ۱۲ و جدول 5.2 باید یک حکم را بگویند (ایراد ۱ بازبینِ ۲۵ نوامبر)
    for needle, label in [
        ("6 قوی", "F3 count: 6 strong printed"),
        ("5 ضعیف", "F3 count: 5 weak printed"),
        ("3 بی‌اثر", "F3 count: 3 none printed"),
    ]:
        has(needle, label)

    # عنوانِ سند باید با وضعیتِ میانی یکی باشد (ایراد ۵)
    has("پیش‌نویسِ نهاییِ مرحلهٔ میانی", "mid-stage title used")

    # سرآمدِ پیوستِ الف باید با شمارِ واقعیِ ردیف‌هایش بخواند
    m = re.search(r"## پیوست الف:.*?\((\d+) مورد\)", text)
    i, j = text.find("## پیوست الف"), text.find("## پیوست ب")
    seg = text[i:j] if i >= 0 and j > i else ""
    rows = len(re.findall(r"^\| \d+ \|", seg, flags=re.M))
    head = int(m.group(1)) if m else -1
    n_docs = len(re.findall(r"^\| \d+ \|", AUDIT_LOG.read_text(encoding="utf-8"), flags=re.M)) if AUDIT_LOG.is_file() else -1
    out.append(("appendix heading matches its rows", head >= 0 and head == rows, f"head={head} rows={rows}"))
    out.append(("DOCS_AUDIT.md holds every item", n_docs >= rows, f"audit={n_docs} thesis_rows={rows}"))

    # هیچ ارجاعِ «بند N» نباید به موردی برود که در جدولِ رساله نیست
    fa_num = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
    refs = {int(x.translate(fa_num)) for x in re.findall(r"پیوست[ِ ]?الف[،, ]+بند\s*([0-9۰-۹]+)", text)}
    for n in sorted(refs):
        present = bool(re.search(rf"^\| {n} \|", seg, flags=re.M))
        out.append((f"appendix ref {n} resolves in thesis table", present,
                    "ok" if present else "item lives only in DOCS_AUDIT.md"))

    # بررسی‌هایِ این دور (بازبینِ میزِ ادعاها و بسته‌شدنِ ممیزیِ گروهی، ۲۵ نوامبر):
    # اگر این جمله‌ها از متن بیرون بروند، یعنی ادعا یا شاهدش حذف شده است.
    for needle, label in [
        ("results/group_judge_gpu_remove.json", "group-judge valid run cited"),
        ("۱۷ پرسش معتبر", "group-judge sample size printed"),
        ("[ثابت‌نشدن]", "fifth credibility label used"),
        ("ρ ≥ 0.70", "near-judge threshold stated"),
        ("هفتِ منتشرشده", "reverse group counted as seven published"),
        ("بند ۴۷", "deltaNLL scale-drift item referenced"),
        ("dnll_scale_drift_diag.json", "band-47 diagnostic output cited"),
        ("کیتاگاوا", "Kitagawa decomposition mentioned"),
        ("ids[:, :384]", "old head-truncation code cited"),
        ("results/task_accuracy.json", "task-accuracy result cited"),
        ("1146", "three-source review count printed"),
        ("۴ از ۲۰", "Semantic Scholar partial coverage disclosed"),
        ("tools/assets/fonts", "bundled Persian font cited"),
        ("results/native_mask_probe.json", "6.15 native-mask probe output cited"),
        ("results/evict_matrix_compare.json", "6.16 evict-vs-remove comparison output cited"),
        ("### 6.16.", "section 6.16 present"),
        ("report_only", "6.16 exploratory verdict label stated"),
        ("### 6.17.", "section 6.17 present"),
        ("results/neutral_probe.json", "6.17 neutral-probe output cited"),
        ("results/neutral_probe_by_category.json", "6.17 per-category breakdown cited"),
        ("results/matrix_refresh_compare.json", "matrix-refresh (3.1 package) comparison cited"),
        ("results/matrix_refresh_ranking.json", "final 3-model ranking table cited"),
        ("نگرانی برجا است", "6.17 revised verdict (concern open) printed"),
        ("results/inverted_group_recount.json", "inverted-group recount cited"),
        ("results/method_identity_refresh.json", "refreshed identity recount cited"),
        ("نتیجۀ اجرایِ ۴۶پرسشی", "48-prompt probe result appended to 6.17"),
    ]:
        has(needle, label)

    # گامِ یازدهم: استنادِ سند به فرآورده‌هایِ محافظت‌شده باید سرِ جایش بماند
    for needle in _GUARD_CITED:
        has(needle, f"guarded artifact cited: {needle}")

    # شکل‌هایِ برداری (دورِ پنجم): لینکِ هر شکل باید به فایلی موجود برود و
    # فایلِ سازنده‌اش هم در مخزن باشد؛ وگرنه شکلِ شکسته در سند می‌ماند.
    fig_dir = ROOT / "results" / "figures"
    for stem in ["fig_matrix_rho", "fig_position_share", "fig_surrogates", "fig_validity_x8"]:
        linked = f"results/figures/{stem}.svg" in text
        on_disk = (fig_dir / f"{stem}.svg").is_file()
        out.append((f"figure {stem}: linked and built", linked and on_disk,
                    "ok" if linked and on_disk else f"linked={linked} file={on_disk}"))

    # بررسی‌هایِ نگارشی (بازبین ۲۵ نوامبر، بخشِ ۴٫۲): یکدستیِ ارقام و رسم‌الخط
    style = [
        (r"[۰-۹]\.[۰-۹]", "no Persian digits joined by a Latin dot"),
        (r"[0-9]\.[۰-۹]", "no Latin digit + dot + Persian digit mixes (e.g. 5.۳)"),
        (r"[0-9]٫[0-9]", "no Latin digits joined by a Persian decimal comma"),
        (r"(?:شکل|جدول)\s+[۰-۹]+(?:[٫.][۰-۹]+)+", "figure/table refs keep Latin numerals"),
        (r"نسخهٔ?\s*[۰-۹]+٫[۰-۹]+", "version tags keep Latin numerals"),
        (r"(?:ادامه|نقطه|سطح|حافظه)ه\u200cی", "ezefe style uses هٔ not ه‌ی"),
        (r"[\[\s(،]-[0-9]+\.[0-9]", "negative numbers use the Unicode minus (−)"),
    ]
    for pat, label in style:
        n = len(re.findall(pat, text))
        out.append((f"style: {label}", n == 0, "clean" if n == 0 else f"{n} occurrences"))

    # بررسی‌هایِ کتاب‌شناختی (بخش ۴٫۳ِ دورِ چهارم): هر روشِ به‌کاررفته منبعی
    # در پیوستِ ث داشته باشد و سالِ دو روش با سالِ همایششان بخواند
    i2, j2 = text.find("## پیوست ث"), text.find("## پیوست ج")
    bib = text[i2:j2] if i2 >= 0 and j2 > i2 else ""
    sources = ["StreamingLLM", "H2O", "SnapKV", "FastGen", "Quest", "PyramidKV",
               "AdaKV", "SparQ", "DuoAttention", "KIVI", "KVQuant", "Palu",
               "KVzip", "Duet", "RDKV", "RocketKV", "SpecAttn", "ForesightKV",
               "KVPop", "LUKV", "Scissorhands", "Carbonell"]
    missing = [s for s in sources if s.lower() not in bib.lower()]
    out.append(("bibliography: every used method has a source", not missing,
                "all 22 present" if not missing else ", ".join(missing)))
    out.append(("bibliography: PyramidKV year matches venue (ICLR 2024)",
                "Cai et al. (2024) PyramidKV (ICLR)" in bib, "Cai et al. (2024)"))
    out.append(("bibliography: AdaKV year matches venue (NeurIPS 2024)",
                "Feng et al. (2024) AdaKV (NeurIPS)" in bib, "Feng et al. (2024)"))

    # بررسیِ نمودارهایِ متنی (بازبین ۲۵ نوامبر، بخشِ ۴٫۱): طولِ میله‌ها با اعداد
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from chart_lint import lint as chart_lint
        bad = chart_lint(text)
        out.append(("style: ascii bars proportional to their printed values",
                    not bad, "clean" if not bad else "; ".join(bad[:3])[:150]))
    except Exception as exc:  # noqa: BLE001
        out.append(("style: chart lint runnable", False, str(exc)[:100]))
    return out


def main() -> int:
    fails = []
    rows = []
    checks = text_checks()
    for label, base, step, path, expected, tol in CLAIMS:
        try:
            raw = get(load(base, step), path)
            if isinstance(raw, (list, dict)):
                raw = len(raw)  # container-valued path asserts its size
        except Exception as exc:  # noqa: BLE001
            fails.append(f"{label}: cannot read {path} ({exc})")
            rows.append({"claim": label, "raw": None, "thesis": expected, "ok": False})
            continue
        ok = (raw == expected) if tol is None else (abs(raw - expected) <= tol)
        mark = "ok  " if ok else "FAIL"
        shown = round(raw, 4) if isinstance(raw, float) else raw
        if isinstance(shown, (dict, list)):
            shown = f"<{type(shown).__name__} len={len(shown)}>"
        print(f"[{mark}] {label:42s} raw = {shown}")
        rows.append({"claim": label, "raw": raw, "thesis": expected, "ok": ok})
        if not ok:
            fails.append(f"{label}: raw={str(raw)[:120]} vs thesis={expected}")
    print(f"\n{len(CLAIMS) - len(fails)}/{len(CLAIMS)} claims match the raw snapshots.")
    for label, ok, detail in checks:
        print(f"[{'ok  ' if ok else 'FAIL'}] {label:42s} {detail}")
        rows.append({"claim": label, "raw": detail, "thesis": "consistent", "ok": ok})
        if not ok:
            fails.append(f"{label}: {detail}")
    total = len(CLAIMS) + len(checks)
    print(f"\n{total - len(fails)}/{total} claims and consistency checks pass.")
    out = ROOT / "results" / "thesis_numbers_audit.json"
    out.write_text(
        json.dumps({"n_claims": total, "n_numeric": len(CLAIMS), "n_text_checks": len(checks),
                    "n_fail": len(fails), "rows": rows},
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
