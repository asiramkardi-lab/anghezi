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
