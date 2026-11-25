"""Parity of our kv_methods against the OFFICIAL repositories (review round-6 §2.3).

Skipped unless FUTUREKL_OFFICIAL_REFS points at clones listed in tools/official_refs.md:
    git clone --depth 1 https://github.com/FasterDecoding/SnapKV  $REFS/snapkv

The pinned file hashes below are the versions we verified; if upstream changes,
the test fails loudly instead of comparing against silently-different code.

Run:  FUTUREKL_OFFICIAL_REFS=/tmp/official_refs backend/.venv/bin/python -m pytest -q tests/test_official_parity.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

REFS_RAW = os.environ.get("FUTUREKL_OFFICIAL_REFS", "")
# absolute sentinel when unset: Path("") resolves relative to the current
# directory and could be shadowed by a same-named folder elsewhere
_REFS_ROOT = Path(REFS_RAW).resolve() if REFS_RAW else Path("/__futurekl_official_refs_missing__")
SNAPKV_UTILS = _REFS_ROOT / "snapkv" / "snapkv" / "monkeypatch" / "snapkv_utils.py"
# sha256 of the official file we read and pinned on 25 Nov 2026 (commit e216ddc):
SNAPKV_PINNED_SHA256 = "d7eddeaf361d9d38be991be734752c831b09f9c95a6e777ac17e7262ca2b4cf5"

needs_refs = pytest.mark.skipif(
    not SNAPKV_UTILS.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to a clone of FasterDecoding/SnapKV (see tools/official_refs.md)",
)


def _load_official():
    spec = importlib.util.spec_from_file_location("official_snapkv_utils", SNAPKV_UTILS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _official_indices(query, key, window: int, n_keep: int, kernel: int, pooling: str):
    """Run the official update_kv and recover the per-head prefix indices it kept.

    The official code keeps the last `window` keys verbatim and gathers the top-n_keep
    prefix positions per head; gather copies rows without arithmetic, so each returned
    prefix row equals exactly one input row -> indices are recovered by exact match.
    """
    import torch

    mod = _load_official()
    q = torch.tensor(query[None], dtype=torch.float32)          # (1,H,S,d)
    k = torch.tensor(key[None], dtype=torch.float32)
    v = torch.zeros_like(k)
    cluster = mod.SnapKVCluster(window_size=window, max_capacity_prompt=window + n_keep,
                                kernel_size=kernel, pooling=pooling)
    k_out, _ = cluster.update_kv(k, q, v, None, 1)
    s = key.shape[-2]
    out = []
    for h in range(key.shape[0]):
        rows = k_out[0, h, :n_keep]                              # compressed prefix part
        idx = []
        for r in rows:
            hits = np.flatnonzero((key[h, : s - window] == r.numpy()).all(axis=-1))
            assert len(hits) == 1, "ambiguous row match (should not happen with random keys)"
            idx.append(int(hits[0]))
        out.append(set(idx))
    return out


@pytest.mark.parametrize("pooling,ours", [("avgpool", "avg"), ("maxpool", "max")])
@needs_refs
def test_snapkv_parity_official_update_kv(pooling, ours):
    assert hashlib.sha256(SNAPKV_UTILS.read_bytes()).hexdigest() == SNAPKV_PINNED_SHA256, \
        "official SnapKV file changed upstream; re-verify before trusting this test"
    import torch
    torch.manual_seed(7)
    from app.kv_methods.base import LayerContext
    from app.kv_methods.snapkv import SnapKV

    rng = np.random.default_rng(7)
    h, s, d, w, k_keep = 4, 256, 32, 64, 48
    key = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    query = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    # widen the score margins so a float32-vs-float64 tie cannot flip top-k
    query[:, -w:, :] *= 3.0

    off = _official_indices(query, key, w, k_keep, 5, pooling)

    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=d, keys=key.astype(np.float64),
                       queries=query.astype(np.float64),
                       attn=np.zeros((h, 1, 1), dtype=np.float32),   # unused when Q/K given
                       budget=w + k_keep, observation_window=w)
    res = SnapKV(pool_kernel=5, pooling=ours).select_keep_mask(ctx)
    from app.kv_methods.snapkv import observation_window_attention
    head_scores, _w = observation_window_attention(ctx, 5, ours)     # (heads, seq) pooled per head
    for hi in range(h):
        mine = set(np.flatnonzero(res.per_head_keep_mask[hi]))
        mine_pref = np.array(sorted(i for i in mine if i < s - w))
        off_pref = np.array(sorted(off[hi]))
        assert {i for i in mine if i >= s - w} == set(range(s - w, s)), "window must be kept verbatim"
        assert len(mine_pref) == len(off_pref) == k_keep
        # Exact-equality of the index sets would be wrong here: with float32 official vs
        # float64 ours, two prefix columns can tie to the bit in float32 (verified: a tie at
        # score 0.8572135 for seed 7), and top-k then picks arbitrarily.  The algorithm-level
        # invariant is that both select the SAME multiset of pooled scores; assert that, and
        # require the index sets to match exactly whenever there is no boundary tie.
        mine_scores = np.sort(head_scores[hi][mine_pref])
        off_scores = np.sort(head_scores[hi][off_pref])
        assert np.allclose(mine_scores, off_scores, rtol=0, atol=1e-9), \
            f"head {hi}: pooled-score multiset differs from official (real parity break)"
        # no cut-boundary ambiguity -> the index sets must agree exactly
        cut = mine_scores[0]                                    # k-th largest kept score
        excluded_pref = np.setdiff1d(np.arange(s - w), mine_pref)
        cut_ambiguous = (head_scores[hi][excluded_pref] >= cut - 1e-6).any() if len(excluded_pref) else False
        if not cut_ambiguous:
            assert set(mine_pref.tolist()) == off[hi], f"head {hi}: index sets differ with no tie"


# --------------------------------------------------------------------------- H2O
H2O_UTILS = _REFS_ROOT / "h2o/h2o_hf/utils_lm_eval/modify_llama.py"
# sha256 of the official file pinned 25 Nov 2026 (commit ac75c2a8):
H2O_PINNED_SHA256 = "d2190922056dbe25e47dfe45fef76b5f08ff05954bdeecec7d376f72e93804e1"
# the ACTIVE scoring block in LlamaAttention_heavy_hitter.forward ("global
# statistics" variant; the local variant above it is commented out upstream).
H2O_BLOCK_START = "# Heavy Hitter Mask (Based on global statistics)"
H2O_BLOCK_END = "attn_weights[~mask_bottom] = torch.finfo(attn_weights.dtype).min"

needs_h2o = pytest.mark.skipif(
    not H2O_UTILS.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to a clone of FMInference/H2O (see tools/official_refs.md)",
)


def _official_h2o_block():
    """Extract the official computation block VERBATIM (contract: never hand-rewrite)."""
    lines = H2O_UTILS.read_text().splitlines()
    starts = [i for i, ln in enumerate(lines) if H2O_BLOCK_START in ln]
    ends = [i for i, ln in enumerate(lines) if H2O_BLOCK_END in ln]
    assert len(starts) == 1 and len(ends) == 1, "official block markers moved"
    assert ends[0] > starts[0]
    block = "\n".join(ln[8:] for ln in lines[starts[0] + 1: ends[0] + 1])   # strip 8-space indent
    import textwrap
    return textwrap.dedent(block)


@needs_h2o
def test_h2o_parity_official_global_statistics_block():
    assert hashlib.sha256(H2O_UTILS.read_bytes()).hexdigest() == H2O_PINNED_SHA256, \
        "official H2O file changed upstream; re-verify before trusting this test"
    import torch
    from app.kv_methods.base import LayerContext
    from app.kv_methods.h2o import H2O

    rng = np.random.default_rng(11)
    h, s, d = 4, 256, 32
    heavy_budget, recent_budget = 48, 25          # recent == int(0.1 * s), official formula
    q = torch.tensor(rng.normal(0, 1, (1, h, s, d)).astype(np.float32))
    k = torch.tensor(rng.normal(0, 1, (1, h, s, d)).astype(np.float32))
    logits = q @ k.transpose(2, 3) / math.sqrt(d)
    causal = torch.zeros(s, s)
    causal.masked_fill_(torch.triu(torch.ones(s, s, dtype=torch.bool), 1),
                        torch.finfo(torch.float32).min)
    attn_weights = (logits + causal[None, None]).clone()   # exactly what forward passes in

    ns = {"torch": torch, "nn": torch.nn, "attn_weights": attn_weights.clone(),
          "heavy_budget": heavy_budget, "recent_budget": recent_budget}
    exec(_official_h2o_block(), ns)                          # noqa: S102 — pinned verbatim block
    off_mask = ns["mask_bottom"][0]                          # (H, S, S) bool
    off_sum = ns["tmp_sum"][0]                               # (H, S) received attention

    # our method sees the same softmaxed attention the block computed
    p = torch.softmax(attn_weights, dim=-1).numpy()[0]       # (H, S, S) float32
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=d,
                       keys=k[0].numpy(), queries=q[0].numpy(),
                       attn=p, budget=heavy_budget + recent_budget,
                       observation_window=32)
    res = H2O().select_keep_mask(ctx)
    assert res.info["recent_budget"] == recent_budget and res.info["heavy_budget"] == heavy_budget

    received_h = p.sum(axis=1)                               # (H, S) our per-head received
    assert np.allclose(received_h, off_sum.numpy(), rtol=1e-3, atol=1e-5), \
        "received-attention column sum diverges from the official tmp_sum"

    for hi in range(h):
        off_row = set(int(x) for x in np.flatnonzero(off_mask[hi, s - 1].numpy()))
        mine = set(int(x) for x in np.flatnonzero(res.per_head_keep_mask[hi]))
        # Official band (tril&triu, |i-j| <= recent) is INCLUSIVE -> recent+1
        # trailing tokens on the last row; our documented adaptation uses the
        # trailing `recent` tokens. Assert each band, then compare the heavy
        # parts on the full score vector.
        off_band = set(range(max(s - 1 - recent_budget, 0), s))
        band = set(range(s - recent_budget, s))
        assert off_band <= off_row and band <= mine, "recent band missing"
        # the official topk indices are visible in tmp_topk: the final row must be
        # EXACTLY heavy ∪ band (scatter-union construction, no float judgement here)
        off_top = set(int(x) for x in ns["tmp_topk"][0, hi].tolist())
        assert off_row == off_top | off_band, f"head {hi}: official row != heavy ∪ band"
        # our heavy selection on the same score vector, tie-tolerant
        mine_heavy = set(np.argsort(-received_h[hi], kind="stable")[:heavy_budget].tolist())
        so = np.sort(received_h[hi][sorted(off_top)])
        sm = np.sort(received_h[hi][sorted(mine_heavy)])
        assert np.allclose(so, sm, rtol=0, atol=1e-6), \
            f"head {hi}: heavy-hitter score multiset differs from official"
        excluded = np.setdiff1d(np.arange(s), sorted(mine_heavy))
        cut = so[0] if len(so) else -np.inf
        if not (received_h[hi][excluded] >= cut - 1e-6).any():   # no boundary tie
            assert off_top == mine_heavy, f"head {hi}: heavy sets differ with no tie"


# --------------------------------------------------------------------------- PyramidKV
PKV_UTILS = _REFS_ROOT / "pyramidkv/pyramidkv/pyramidkv_utils.py"
# sha256 of the official file pinned 25 Nov 2026 (commit 68cd9551):
PKV_PINNED_SHA256 = "a8a1e8139a8c24a03df87ba0b8362296a613a7b7a38dd4a026087d7ac2b37ce4"

needs_pkv = pytest.mark.skipif(
    not PKV_UTILS.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to a clone of zefan-cai/pyramidkv (see tools/official_refs.md)",
)


def _load_pkv_official():
    sys.path.insert(0, str(PKV_UTILS.parent.parent))
    import pyramidkv.pyramidkv_utils as mod
    return mod


@needs_pkv
@pytest.mark.parametrize("layer_idx", [0, 10, 31])
def test_pyramidkv_parity_official_cluster(layer_idx):
    assert hashlib.sha256(PKV_UTILS.read_bytes()).hexdigest() == PKV_PINNED_SHA256, \
        "official PyramidKV file changed upstream; re-verify before trusting this test"
    import torch
    from app.kv_methods.base import LayerContext
    from app.kv_methods.pyramidkv import PyramidKV
    from app.kv_methods.snapkv import observation_window_attention

    mod = _load_pkv_official()
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    h, s, d, w, cap = 4, 1024, 32, 64, 256           # official defaults w=64, cap=256
    k = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    q = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    q[:, -w:, :] *= 3.0                              # widen score margins vs fp32 ties
    kt = torch.tensor(k[None]); qt = torch.tensor(q[None]); vt = torch.zeros_like(qt)

    cluster = mod.PyramidKVCluster(num_hidden_layers=32, window_size=w,
                                   max_capacity_prompt=cap, kernel_size=5,
                                   pooling="avgpool", beta=20, num_layers=32,
                                   layer_idx=layer_idx)
    k_out, _ = cluster.update_kv(kt, qt, vt, None, 1)
    n_pref = k_out.shape[2] - w                      # official prefix capacity this layer
    off = []
    for hi in range(h):
        idx = []
        for r in k_out[0, hi, :n_pref]:
            hits = np.flatnonzero((k[hi, : s - w] == r.numpy()).all(axis=-1))
            assert len(hits) == 1, "ambiguous row match (should not happen with random keys)"
            idx.append(int(hits[0]))
        off.append(set(idx))

    # the harness budget maps to the official span: budget - window == cap - window
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=d,
                       keys=k.astype(np.float64), queries=q.astype(np.float64),
                       attn=np.zeros((h, 1, 1), dtype=np.float32),
                       budget=cap, observation_window=w,
                       layer_idx=layer_idx, num_layers=32)
    assert PyramidKV()._layer_capacity(ctx, w) == n_pref, \
        "our per-layer budget schedule diverges from the official cluster"
    res = PyramidKV(pool_kernel=5, pooling="avg").select_keep_mask(ctx)
    head_scores, _w = observation_window_attention(ctx, 5, "avg")
    for hi in range(h):
        mine = set(int(x) for x in np.flatnonzero(res.per_head_keep_mask[hi]))
        assert {i for i in mine if i >= s - w} == set(range(s - w, s)), "window verbatim"
        mine_pref = sorted(i for i in mine if i < s - w)
        assert len(mine_pref) == len(off[hi]) == n_pref
        ms, os_ = np.sort(head_scores[hi][mine_pref]), np.sort(head_scores[hi][sorted(off[hi])])
        assert np.allclose(ms, os_, rtol=0, atol=1e-9), \
            f"head {hi}: pooled-score multiset differs from official"
        excluded = np.setdiff1d(np.arange(s - w), mine_pref)
        cut_amb = (head_scores[hi][excluded] >= ms[0] - 1e-6).any() if len(excluded) else False
        if not cut_amb:
            assert set(mine_pref) == off[hi], f"head {hi}: index sets differ with no tie"


# --------------------------------------------------------------------------- AdaKV
ADAKV_UTILS = _REFS_ROOT / "adakv/adaptive_snapkv/monkeypatch/snapkv_utils.py"
# sha256 of the official file pinned 25 Nov 2026 (commit 04497ab):
ADAKV_PINNED_SHA256 = "16ae10649a54fd5dad7d8a177d153d6d23096ff65b3061b07801155a658d14be"

needs_adakv = pytest.mark.skipif(
    not ADAKV_UTILS.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to a clone of FFY0/AdaKV (see tools/official_refs.md)",
)


@needs_adakv
def test_adakv_parity_official_cluster():
    assert hashlib.sha256(ADAKV_UTILS.read_bytes()).hexdigest() == ADAKV_PINNED_SHA256, \
        "official AdaKV file changed upstream; re-verify before trusting this test"
    import torch
    sys.path.insert(0, str(ADAKV_UTILS.parents[2]))   # .../adakv (holds adaptive_snapkv/)
    import types
    # the official MODULE imports flash_attn at top level, but the scoring /
    # adaptive-budget path under test uses plain torch matmul only; the stub is
    # never called. The pinned sha256 above still pins the tested code itself.
    if "flash_attn" not in sys.modules:
        stub = types.ModuleType("flash_attn")
        stub.flash_attn_func = stub.flash_attn_varlen_func = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("flash_attn stub must not be called by the tested path"))
        sys.modules["flash_attn"] = stub
    from adaptive_snapkv.monkeypatch.snapkv_utils import AdaptiveSnapKVCluster
    from app.kv_methods.base import LayerContext
    from app.kv_methods.adakv import AdaKV

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    h, s, d, w, cap = 4, 512, 32, 32, 128            # official defaults w=32, kernel 7
    k = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    q = rng.normal(0, 1, (h, s, d)).astype(np.float32)
    q[:, -w:, :] *= 3.0
    kt = torch.tensor(k[None]); qt = torch.tensor(q[None]); vt = torch.zeros_like(qt)

    cluster = AdaptiveSnapKVCluster(window_size=w, kernel_size=7, pooling="maxpool",
                                    base_capacity=cap, floor_alpha=0.25, skip=0,
                                    normalize=False, layer_idx=5,
                                    num_hidden_layers=34, pyram_mode=False,
                                    gqa_support=False, num_key_value_groups=1)
    k_flat, _ = cluster.update_kv(kt, qt, vt)         # flattened per-head blocks
    k_np = k_flat.numpy()

    # segment the flattened blocks: every head block ends with the window rows
    # s-w..s-1 in ascending order; rows are unique (random keys -> exact match)
    def row_tok(row):
        m = np.nonzero((k.reshape(-1, d) == row).all(axis=1))[0]
        assert len(m) == 1, "ambiguous row"
        return int(m[0]) // s, int(m[0]) % s

    off = [set() for _ in range(h)]
    pos = 0
    for hi in range(h):
        seen_pref, expect_win = [], 0
        while True:
            hh, tok = row_tok(k_np[pos])
            assert hh == hi, f"row {pos}: head {hh} != {hi}"
            pos += 1
            if tok == s - w + expect_win:
                expect_win += 1
                if expect_win == w:
                    break                            # full window tail consumed
            else:
                seen_pref.append(tok)
        assert expect_win == w, "window tail not found intact"
        off[hi] = set(seen_pref)

    # causal softmax attention — exactly the support the official cluster
    # reconstructs from Q/K (softmax over columns <= query position)
    logits = qt @ kt.transpose(2, 3) / math.sqrt(d)
    causal = torch.full((s, s), torch.finfo(torch.float32).min)
    causal = torch.triu(causal, diagonal=1)
    attn = torch.softmax(logits + causal[None, None], dim=-1).numpy()[0]
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=d,
                       keys=k.astype(np.float64), queries=q.astype(np.float64),
                       attn=attn,
                       budget=cap, observation_window=w, layer_idx=5, num_layers=34)
    res = AdaKV().select_keep_mask(ctx)
    head_scores, _w = AdaKV()._head_scores(ctx)
    for hi in range(h):
        mine = set(int(x) for x in np.flatnonzero(res.per_head_keep_mask[hi]))
        assert {i for i in mine if i >= s - w} == set(range(s - w, s))
        mine_pref = sorted(i for i in mine if i < s - w)
        assert len(mine_pref) == len(off[hi]), \
            f"head {hi}: quota differs ({len(mine_pref)} vs official {len(off[hi])}) -- adaptive budget mismatch"
        ms = np.sort(head_scores[hi][mine_pref])
        os_ = np.sort(head_scores[hi][sorted(off[hi])])
        assert np.allclose(ms, os_, rtol=0, atol=1e-7), f"head {hi}: score multiset differs"
        excluded = np.setdiff1d(np.arange(s - w), mine_pref)
        cut_amb = (head_scores[hi][excluded] >= ms[0] - 1e-5).any() if len(excluded) else False
        if not cut_amb:
            assert set(mine_pref) == off[hi], f"head {hi}: index sets differ with no tie"


# --------------------------------------------------------------------------- FastGen
# Ge et al., "Model Tells You What to Discard" (ICLR 2024). The authors' repo
# machilusZ/FastGen is README-only and officially redirects to the community
# reproduction AnswerDotAI/cold-compress; KVCacheHybrid there is "mostly follows
# the logic in FastGen". We pin both the code file and the fastgen.yaml menu.
FG_CACHE = _REFS_ROOT / "cold-compress" / "cache.py"
FG_YAML = _REFS_ROOT / "cold-compress" / "cache_configs" / "fastgen.yaml"
# sha256 pinned 25 Nov 2026 (cold-compress commit 15bb3005):
FG_PINNED_SHA256 = "cd61b67eded9f2e9599b30616932e73e28d54cc9810edff5fda13fcb4a9d0ad3"
FG_YAML_PINNED_SHA256 = "cdb1509f2f7f5f87e350417cd769d06d3e74b2bd3406e56d204560fdc0bc3a16"

needs_fastgen = pytest.mark.skipif(
    not (FG_CACHE.is_file() and FG_YAML.is_file()),
    reason="set FUTUREKL_OFFICIAL_REFS to a clone of AnswerDotAI/cold-compress (see tools/official_refs.md)",
)


@needs_fastgen
def test_fastgen_parity_official_hybrid_profiling():
    """Our adaptive core == official profile_attn_heads, verbatim official code.

    Harness adaptation (documented in fastgen.py): the special/punc columns need
    token ids, our LayerContext has none. Here the OFFICIAL special_ids/punc_id
    lists are set empty, so special_mask/punc_mask are all-False and the official
    strategy masks collapse exactly onto our sink | sink_hh | sink_hh_window | full
    menu (global_tokens = sink_tokens = 4). With that setting the per-head
    strategy choice must be identical; the keep-mask then follows deterministically
    from the official mask builders plus the (parity-checked) cum_attn.
    """
    import torch
    import yaml

    assert hashlib.sha256(FG_CACHE.read_bytes()).hexdigest() == FG_PINNED_SHA256, \
        "official cold-compress cache.py changed upstream; re-verify before trusting this test"
    assert hashlib.sha256(FG_YAML.read_bytes()).hexdigest() == FG_YAML_PINNED_SHA256, \
        "official fastgen.yaml changed upstream; re-verify before trusting this test"

    sys.path.insert(0, str(FG_CACHE.parent))       # cold-compress/ (cache.py imports siblings)
    spec = importlib.util.spec_from_file_location("official_cc_cache", FG_CACHE)
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)

    cfg = yaml.safe_load(FG_YAML.read_text())
    strategies = cfg["hybrid_strategies"]
    g_tok = int(cfg["global_tokens"])
    assert [s["strategy"] for s in strategies] == [
        "special", "special_punc", "special_punc_heavy_hitter",
        "special_punc_heavy_hitter_window", "full"], "official menu order changed"

    h, s = 4, 256
    rng = np.random.default_rng(11)
    logits = rng.normal(0, 2.0, (1, h, s, s))
    causal = np.triu(np.full((s, s), -1e30), 1)
    attn_np = np.exp(logits + causal)
    attn_np /= attn_np.sum(axis=-1, keepdims=True)
    attn_t = torch.tensor(attn_np)                                  # (1,h,s,s) float64

    # official object without __init__ (which needs a full model config): only
    # the attributes the tested methods read are set, with fastgen.yaml values.
    cache = cc.KVCacheHybrid.__new__(cc.KVCacheHybrid)
    cache.hybrid_strategies = strategies
    cache.global_tokens = g_tok
    cache.min_recovery_frac = 0.85
    cache.max_cache_length = s                                      # prefill only
    cache.requires_special = True
    cache.requires_punc = True
    cache.special_ids = torch.zeros(0, dtype=torch.long)            # harness: no token ids
    cache.punc_ids = torch.zeros(0, dtype=torch.long)

    ids = torch.zeros(1, s, dtype=torch.long)
    off_strat, off_sp, off_pu, off_mask_opt, off_cum = cache.profile_attn_heads(
        0, attn_t, input_ids=ids)
    assert bool(off_sp.sum()) == 0 and bool(off_pu.sum()) == 0     # empty-id precondition

    # official per-strategy recovery scores, recomputed with the official builder
    masks = cache.build_masks(off_cum, off_sp, off_pu, total_len=s)
    scores_off = attn_t.expand(masks.shape[0], -1, -1, -1) \
        .masked_fill(~masks, 0).sum(dim=-1).mean(dim=-1)            # (strat, heads)

    from app.kv_methods.base import LayerContext
    from app.kv_methods.fastgen import FastGen

    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=8,
                       keys=np.zeros((h, s, 8)), queries=np.zeros((h, s, 8)),
                       attn=attn_np[0].astype(np.float32), budget=s,
                       sink_tokens=g_tok, observation_window=32)
    ours = FastGen()
    cum_ours = ours._cum_attn(ctx)                                  # float64 profile
    assert np.allclose(cum_ours, off_cum.numpy(), rtol=0, atol=1e-8), "cum_attn differs"

    res = ours.select_keep_mask(ctx)
    chosen = res.info["chosen_policy_per_head"]
    name_of = {0: "sink", 2: "sink_hh", 3: "sink_hh_window", 4: "full"}
    for hi in range(h):
        idx = int(off_strat[hi])
        assert idx != 1, "special_punc picked: ties must resolve to the cheaper index"
        assert chosen[hi] == name_of[idx], \
            f"head {hi}: official strategy {idx} ({name_of.get(idx)}) vs ours {chosen[hi]}"
        # official first-cheapest argmax must agree with our recovery rule
        sc = scores_off[:, hi].numpy()
        first = int(np.argmax(sc >= 0.85)) if (sc >= 0.85).any() else len(strategies) - 1
        assert first == idx, f"head {hi}: official argmax {first} vs picked {idx}"
        assert (sc[:idx] < 0.85).all(), f"head {hi}: a cheaper strategy also recovered"
    # the chosen strategy's official last-row fill-mask must match the size our
    # priority set implies (sink ∪ hh ∪ per-query band at the final row)
    w_off = max(1, int(0.3 * s))
    num_hh = math.ceil(min(0.3 * s, s - g_tok))
    for hi in range(h):
        idx = int(off_strat[hi])
        row = off_mask_opt[hi].numpy()
        if idx == 0:
            exp = g_tok
        elif idx == 2:
            exp = len({*range(g_tok), *sorted(np.argsort(-off_cum.numpy()[hi][g_tok:])[:num_hh] + g_tok)})
        elif idx == 3:
            band = set(range(s - w_off, s))
            hh = set(int(x) + g_tok for x in np.argsort(-off_cum.numpy()[hi][g_tok:])[:num_hh])
            exp = len(band | hh | set(range(g_tok)))
        else:
            exp = s
        assert int(row.sum()) == exp, f"head {hi}: official fill-mask size {int(row.sum())} != {exp}"


# --------------------------------------------------------------------------- DuoAttention
# mit-han-lab/duo-attention (ICLR 2025), commit fe93c314. The repo clone kept
# failing (throttled transfers), so the tested files were fetched one-by-one
# from raw.githubusercontent at the pinned commit; sha256 pins the content.
# SCOPE: head CLASSIFICATION is trained on synthetic retrieval probes and the
# official artifacts (attn_patterns/*.tsv) exist only for Llama/Mistral
# checkpoints -- our harness uses a documented label-free proxy for it
# (disclosed in duo_attention.py). The parity contract therefore pins the
# SERVING primitive that defines streaming heads: generate_streaming_mask.
DA_STREAM = _REFS_ROOT / "duoattention" / "duo_attn" / "patch" / "streaming_attn.py"
DA_PINNED_SHA256 = "46cf6dc444e2ac48771f0f80a548e8cf644ec6524d1a483a6443d99690a7bfd2"

needs_duo = pytest.mark.skipif(
    not DA_STREAM.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to raw files of mit-han-lab/duo-attention (see tools/official_refs.md)",
)


@needs_duo
def test_duo_attention_parity_official_streaming_mask():
    import importlib.util as ilu

    assert hashlib.sha256(DA_STREAM.read_bytes()).hexdigest() == DA_PINNED_SHA256, \
        "official streaming_attn.py changed upstream; re-verify before trusting this test"
    spec = ilu.spec_from_file_location("official_duo_streaming_attn", DA_STREAM)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)          # xformers/block_sparse_attn are optional

    from app.kv_methods.duo_attention import DuoAttention

    for s_len, sink, recent in [(320, 4, 28), (256, 4, 28), (100, 4, 28),
                                (64, 4, 60), (20, 4, 28)]:
        m = mod.generate_streaming_mask(s_len, sink, recent, "cpu")
        assert m.shape[-1] == (s_len + 7) // 8 * 8        # official 8-rounding
        sq = m[0, 0, :s_len, :s_len].numpy()
        ours = DuoAttention._sink_and_recent_mask(s_len, sink, recent)
        assert np.array_equal(sq[-1], ours), f"last-row mask differs at s={s_len}"
        for i in range(s_len):
            exp = ((np.arange(s_len) < sink) |
                   (np.arange(s_len) >= i + 1 - recent)) & (np.arange(s_len) <= i)
            assert np.array_equal(sq[i], exp), f"row {i} differs at s={s_len}"

    # harness mapping: our method's streaming heads must equal the official
    # last-row mask at the official serving params (sink=4, recent=28)
    rng = np.random.default_rng(11)
    h, s = 8, 384
    causal = np.triu(np.full((h, s, s), -1e30), 1)
    logits = rng.normal(0, 2.0, (h, s, s))
    attn = np.exp(logits + causal)
    attn /= attn.sum(axis=-1, keepdims=True)
    from app.kv_methods.base import LayerContext
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=8,
                       keys=np.zeros((h, s, 8)), queries=np.zeros((h, s, 8)),
                       attn=attn.astype(np.float32), budget=96, sink_tokens=4)
    res = DuoAttention().select_keep_mask(ctx)
    off = mod.generate_streaming_mask(s, 4, 28, "cpu")[0, 0, -1, :s].numpy()
    for hi in range(h):
        if hi in res.info["retrieval_heads"]:
            continue                       # retrieval heads: budget adaptation
        assert np.array_equal(res.per_head_keep_mask[hi], off), \
            f"streaming head {hi}: keep-set != official streaming mask"


# --------------------------------------------------------------------------- LU-KV
# baidu-baige/LU-KV (ICML 2026), commit 1c6c3fd -- kvpress fork; the offline
# budget-curve tables cannot be run in a token-level harness (documented
# adaptation: our solver reproduces the official greedy marginals in closed
# form). The parity contract pins the two deterministic ONLINE blocks of
# LUPress.compress verbatim: sink/window force-keep and per-head top-count
# selection (stable descending argsort, rank < final_keep_per_head).
LU_PRESS = _REFS_ROOT / "lukv" / "kvpress" / "presses" / "LU_press.py"
LU_PINNED_SHA256 = "deb0eb2a5d43c4d88b0e946703d68fbffb719fe4ede25b2e9ab4c51e1a4c9824"

needs_lukv = pytest.mark.skipif(
    not LU_PRESS.is_file(),
    reason="set FUTUREKL_OFFICIAL_REFS to raw files of baidu-baige/LU-KV (see tools/official_refs.md)",
)


@needs_lukv
def test_lukv_parity_official_compress_online_blocks():
    assert hashlib.sha256(LU_PRESS.read_bytes()).hexdigest() == LU_PINNED_SHA256, \
        "official LU_press.py changed upstream; re-verify before trusting this test"
    import torch
    from app.kv_methods.base import LayerContext
    from app.kv_methods.lukv import LUKV

    src = LU_PRESS.read_text()

    def block(start_marker: str, end_marker: str) -> str:
        i = src.index(start_marker)
        j = src.index(end_marker, i) + len(end_marker)
        return "\n".join(l[8:] if l.startswith(" " * 8) else l
                         for l in src[i:j].splitlines())

    force_block = block("if self.sink > 0:", "scores[..., start_idx:] = scores.max().item()")
    select_block = block("if torch.all(num_to_prune_per_head <= 0):",
                         "module.masked_key_indices = (batch_indices, head_indices, pruned_seq_indices)")

    rng = np.random.default_rng(11)
    h, s, w = 4, 512, 32
    causal = np.triu(np.full((h, s, s), -1e30), 1)
    logits = rng.normal(0, 2.0, (h, s, s))
    attn = np.exp(logits + causal)
    attn /= attn.sum(axis=-1, keepdims=True)
    ctx = LayerContext(seq_len=s, num_heads=h, head_dim=8,
                       keys=np.zeros((h, s, 8)), queries=np.zeros((h, s, 8)),
                       attn=attn.astype(np.float32),
                       budget=96, sink_tokens=4, observation_window=w)
    res = LUKV().select_keep_mask(ctx)
    counts = torch.tensor(res.per_head_keep_mask.sum(axis=1), dtype=torch.long)

    # the official press scores tokens with its INNER press; our inner scorer is
    # SnapKV-observation-window (documented adaptation) -- feed its scores, so
    # both sides select over the identical score matrix
    from app.kv_methods.snapkv import observation_window_attention
    inner, _ = observation_window_attention(ctx, 5, "avg")
    raw = inner.astype(np.float64)[None]                        # (1,h,s)

    # official force-keep block (self.sink/self.window = official defaults)
    class _Self:  # minimal namespace for the verbatim block
        sink, window = 4, 32
    scores = torch.tensor(raw)                                  # (1,h,s)
    seq_len = s
    exec(force_block, {"self": _Self(), "scores": scores, "seq_len": seq_len, "torch": torch})
    top = torch.full((h, s), float(raw.max()), dtype=scores.dtype)
    assert torch.equal(scores[0, :, :4], top[:, :4]), "official sink force-keep"
    assert torch.equal(scores[0, :, -w:], top[:, -w:]), "official window force-keep"

    # official per-head top-count selection on the force-kept scores
    class _Module:
        pass
    module = _Module()
    num_to_prune_per_head = s - counts
    # the official block contains an early `return keys, values` -- wrap in a
    # function so exec can run it verbatim outside a method body
    fn_src = "def _official_select():\n" + "".join("    " + l + "\n" for l in select_block.splitlines())
    ns = {"torch": torch, "module": module, "scores": scores, "seq_len": seq_len,
          "num_heads": h, "num_to_prune_per_head": num_to_prune_per_head,
          "final_keep_per_head": counts,
          "keys": scores, "values": scores}
    exec(fn_src, ns)
    ns["_official_select"]()
    kept = np.ones((h, s), dtype=bool)
    if getattr(module, "masked_key_indices", None) is not None:
        b_idx, h_idx, s_idx = (t.numpy() for t in module.masked_key_indices)
        kept[h_idx, s_idx] = False
    assert kept.sum(axis=1).tolist() == counts.tolist(), "per-head kept counts differ"
    for hi in range(h):
        assert np.array_equal(kept[hi], res.per_head_keep_mask[hi]), \
            f"head {hi}: official top-count set differs from ours"
