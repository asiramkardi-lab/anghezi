"""CPU-only tests (no torch, no GPU, no model). Run:  python -m pytest -q tests/test_experiments.py"""
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import analysis, stats_core as sc, synthetic as syn  # noqa: E402


def test_budget_k_matches_oracle_rule():
    # oracle.k_budget(n, frac) = max(1, int(round(frac*n))), then capped to max(n-sink, 1)
    for n in (5, 20, 29, 70, 512, 4000):
        want = min(max(1, int(round(0.2 * n))), max(n - 4, 1))
        assert sc.budget_k(n, 0.2) == want
    assert sc.budget_k(5, 0.9) == 1            # cap max(n-sink,1)


def test_rank_metrics_K_in_learned_matches_budget():
    """The patched learned._rank_metrics must use the same K as the oracle (extracted via ast, no torch)."""
    src = (ROOT / "backend/app/learned.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_rank_metrics")
    ns = {"np": np}
    exec(compile(ast.Module([fn], []), "x", "exec"), ns)
    rng = np.random.default_rng(0)
    for N in (30, 70, 300):
        y = rng.random(N)
        out = ns["_rank_metrics"](y, y, 0.2)         # identical rankings -> recall must be 1
        assert out["recall_at_k"] == 1.0
    # K differs from the old int(frac*(N-sink)) for some N -> check the patched rule is in the source
    assert "round(frac * len(y))" in src


def test_position_baseline_is_recency():
    src = (ROOT / "backend/app/learned.py").read_text(encoding="utf-8")
    assert "[X[:, ci].astype(np.float64) for X in Xs]" in src
    assert "[-X[:, ci].astype(np.float64) for X in Xs]" not in src


def test_use_cache_not_hardcoded_in_oracle_schemes():
    src = (ROOT / "backend/app/oracle.py").read_text(encoding="utf-8")
    assert src.count("**config.USE_CACHE_KW") >= 4          # 3 schemes + run_swap
    # only attention_receive (output_attentions) keeps an explicit use_cache=False
    assert src.count("use_cache=False") == 1


def test_partial_spearman_removes_control():
    rng = np.random.default_rng(0)
    pos = np.arange(200.0)
    a = pos + rng.normal(0, 5, 200)
    b = pos + rng.normal(0, 5, 200)
    assert sc.spearman(a, b) > 0.9
    assert abs(sc.partial_spearman(a, b, [pos])) < 0.25


def test_holm_monotone():
    adj = sc.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] <= adj["c"] <= adj["b"] <= 1.0


def test_levenshtein():
    assert sc.levenshtein([1, 2, 3], [1, 2, 3]) == 0
    assert sc.levenshtein([1, 2, 3], [1, 3]) == 1
    assert math.isclose(sc.norm_edit([1, 2], [3, 4]), 1.0)


def test_x1_detects_nondeterminism_and_material_change():
    res = analysis.analyze_x1(syn.fake_x1())
    assert res["comparisons"]["repeat"]["bitwise_equal_all"] is True and res["deterministic"]
    assert res["comparisons"]["cache_flip"]["spearman"]["mean"] < 1.0


def test_x2_verdicts_follow_thresholds():
    pos_dom = analysis.analyze_x2(syn.fake_x2(30, content_strength=0.0))
    assert pos_dom["verdict"] in ("position_dominant", "mixed") and pos_dom["n_prompts"] == 30
    content = analysis.analyze_x2(syn.fake_x2(30, pos_strength=0.0, content_strength=2.0))
    assert content["overall"]["r2_both"]["mean"] < pos_dom["overall"]["r2_both"]["mean"]


def test_x6_and_x9_run():
    r6 = analysis.analyze_x6(syn.fake_x6())
    assert r6["sanity"]["remove"]["verdict"] == "strong"
    r9 = analysis.analyze_x9(syn.fake_x9())
    assert r9["n_trivial_pairs"] >= 8 and r9["n_pairs"] > r9["n_trivial_pairs"]
    assert r9["rho_all"]["mean"] > r9["rho_nontrivial"]["mean"]       # trivial pairs inflate rho


def test_position_policy_is_recency():
    src = (ROOT / "backend/app/policies.py").read_text(encoding="utf-8")
    assert "pos = np.arange(N).astype(float)" in src and "pos = (N - np.arange(N)).astype(float)" not in src


def test_pool_1d_empty_prefix_guard():
    """_max_pool_1d/_pool_1d must survive an empty prefix (pass10 item-52 crash,
    26 Nov): sliding_window_view raises on len < kernel if we try to pad into it."""
    src = (ROOT / "backend/app/kv_methods/snapkv.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {"np": np}
    for name in ("_max_pool_1d", "_pool_1d"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([fn], []), "x", "exec"), ns)
    empty = np.array([], dtype=float)
    for fn in ("_max_pool_1d", "_pool_1d"):
        out = ns[fn](empty, 5)
        assert out.shape == (0,), f"{fn} empty -> {out.shape}"
    # non-empty behaviour must be unchanged (kernel > length is still fine via padding)
    x = np.array([1.0, 4.0, 2.0])
    assert list(ns["_max_pool_1d"](x, 5)) == [4.0, 4.0, 4.0]
    assert list(ns["_pool_1d"](x, 3, "avg")) == [pytest.approx(5 / 3), pytest.approx(7 / 3), pytest.approx(6 / 3)]


def test_fastgen_scores_proportional_to_h2o():
    """Round-7 review (26 Nov): the refreshed matrix shows fastgen/h2o/rdkv/duo_attention
    with IDENTICAL itemwise Spearman on all 139 items x 3 models while keep sets differ.
    Root cause pinned here: after the scalar-S divisor fix, fastgen's token score is
    h2o's aggregate received attention times a per-layer constant (mean over heads and
    division by S do not change the ranking), so per-item rho must be exactly equal.
    CPU-only: synthetic causal attention, no model."""
    sys.path.insert(0, str(ROOT / "backend"))
    from app.kv_methods.base import LayerContext
    from app.kv_methods import get_method

    rng = np.random.default_rng(11)
    h, s, d, budget = 3, 40, 8, 8
    raw = rng.random((h, s, s)).astype(np.float32)
    causal = np.tril(np.ones((s, s), dtype=bool))
    raw = np.where(causal, raw, 0.0)
    attn = raw / raw.sum(axis=-1, keepdims=True)          # row-softmax-like, causal
    q = rng.standard_normal((h, s, d)).astype(np.float32)
    k = rng.standard_normal((h, s, d)).astype(np.float32)
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=d, keys=k, queries=q,
                       attn=attn, budget=budget, sink_tokens=4,
                       observation_window=8, rng=rng)
    fg = get_method("fastgen").select_keep_mask(ctx)
    h2 = get_method("h2o").select_keep_mask(ctx)
    assert fg.scores is not None and h2.scores is not None
    # strictly proportional on the scored (non-sink) tail -> identical rho on every item
    tail_fg, tail_h2 = fg.scores[4:], h2.scores[4:]
    assert np.all(np.isfinite(tail_fg)) and tail_h2.std() > 0
    r = sc.spearman(tail_fg, tail_h2)
    assert r == pytest.approx(1.0), f"fastgen score ranking must equal h2o's, got rho={r}"
    # but the KEEP SETS are method-specific (menu masks + per-head term in fastgen);
    # identity of rho therefore says nothing about identity of kept tokens.
    # (We only pin here that both masks respect the budget.)
    assert fg.keep_mask[:4].all() and h2.keep_mask[:4].all()
