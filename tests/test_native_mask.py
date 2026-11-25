"""CPU unit tests for the native per-layer mask machinery (§2.3).

No real model needed: the mask builder is pure tensor math and the context
manager only requires a model-shaped object (config + decoder ModuleList).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.native_mask import (build_native_4d_mask, find_decoder_layers,  # noqa: E402
                             layer_types_and_window, per_layer_mask_context)

NEG = torch.finfo(torch.float32).min

def _visible(m4d: torch.Tensor) -> np.ndarray:
    return m4d[0, 0].numpy() > NEG / 2

def test_builder_full_layer_causal_and_keep():
    N, T = 6, 10
    keep = np.array([True, False, True, False, False, True])
    vis = _visible(build_native_4d_mask(keep, T, N, sliding=False, window=None,
                                        dtype=torch.float32, device=torch.device("cpu")))
    for i in range(T):
        for j in range(T):
            expect = (j <= i) and (keep[j] if j < N else True) or (i == j)
            assert vis[i, j] == expect, (i, j)

def test_builder_all_keep_equals_pure_causal():
    N = T = 8
    keep = np.ones(N, dtype=bool)
    m = build_native_4d_mask(keep, T, N, sliding=False, window=None,
                             dtype=torch.float32, device=torch.device("cpu"))
    causal = torch.triu(torch.full((T, T), NEG), 1)
    assert torch.equal(m[0, 0], causal)

def test_builder_empty_keep_only_diagonal():
    N, T = 5, 7
    keep = np.zeros(N, dtype=bool)
    vis = _visible(build_native_4d_mask(keep, T, N, sliding=False, window=None,
                                        dtype=torch.float32, device=torch.device("cpu")))
    for i in range(T):
        for j in range(T):
            expect = (i == j) or (j >= N and j <= i)     # diagonal + continuation columns
            assert vis[i, j] == expect, (i, j)

def test_builder_sliding_band_union():
    N, T, W = 6, 10, 3
    keep = np.zeros(N, dtype=bool)                      # evict everything...
    vis = _visible(build_native_4d_mask(keep, T, N, sliding=True, window=W,
                                        dtype=torch.float32, device=torch.device("cpu")))
    for i in range(T):
        for j in range(T):
            band = 0 <= i - j < W
            expect = ((j <= i) and band) or (j <= i and j >= N) or (i == j)
            assert vis[i, j] == expect, (i, j)

def test_builder_dtype_min_no_nan():
    keep = np.zeros(4, dtype=bool)
    m = build_native_4d_mask(keep, 6, 4, sliding=False, window=None,
                             dtype=torch.bfloat16, device=torch.device("cpu"))
    assert not torch.isnan(m).any()
    assert (m[0, 0] == 0).sum() >= 6                    # diagonal exists

def test_builder_per_head_shapes_and_sets():
    N, T, H = 5, 8, 3
    keep = np.zeros((H, N), dtype=bool)
    keep[0, 0] = True                                   # head 0 keeps token 0
    keep[2, :2] = True                                  # head 2 keeps 0,1
    m = build_native_4d_mask(keep, T, N, sliding=False, window=None,
                             dtype=torch.float32, device=torch.device("cpu"))
    assert m.shape == (1, H, T, T)
    vis = m[0].numpy() > NEG / 2                        # per-head: (H, T, T)
    assert vis.shape == (H, T, T)
    for hi in range(H):
        for i in range(T):
            for j in range(T):
                expect = (j <= i and (keep[hi, j] if j < N else True)) or i == j
                assert vis[hi, i, j] == expect, (hi, i, j)

class _FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Identity()
        self.seen = []

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                position_ids=None, past_key_values=None, **kwargs):
        self.seen.append(attention_mask)
        return hidden_states

def _fake_model(n_layers=3, layer_types=None):
    layers = nn.ModuleList([_FakeLayer() for _ in range(n_layers)])
    model = SimpleNamespace(config=SimpleNamespace(), model=nn.ModuleDict({"l": layers}),
                            parameters=lambda: iter([torch.zeros(1)]))
    # nn.Module walk needs a real module: wrap
    holder = nn.Module()
    holder.layers = layers
    holder.config = SimpleNamespace(layer_types=layer_types, sliding_window=8)
    return holder

def test_find_layers_and_types():
    model = _fake_model(3, ["full_attention", "sliding_attention", "full_attention"])
    assert len(find_decoder_layers(model)) == 3
    types, sw = layer_types_and_window(model)
    assert types == ["full_attention", "sliding_attention", "full_attention"] and sw == 8

def test_context_installs_and_restores():
    model = _fake_model(2, ["full_attention", "full_attention"])
    layers = find_decoder_layers(model)
    keep = [np.ones(5, dtype=bool), np.zeros(5, dtype=bool)]
    x = torch.zeros(1, 7, 4)
    before = [l.forward.__func__ if hasattr(l.forward, "__func__") else l.forward
              for l in layers]
    with per_layer_mask_context(model, keep, T=7, N=5,
                                layer_types=["full_attention", "full_attention"],
                                sliding_window=None, dtype=torch.float32,
                                device=torch.device("cpu")):
        for l in layers:
            l(x)
        m0, m1 = layers[0].seen[0], layers[1].seen[0]
    assert m0 is not None and m0.shape == (1, 1, 7, 7)
    # layer 0 keeps all -> pure causal; layer 1 keeps none -> diagonal + continuation only
    causal = torch.triu(torch.full((7, 7), NEG), 1)
    assert torch.equal(m0[0, 0], causal)
    vis1 = _visible(m1)
    assert not vis1[3, 1] and vis1[6, 6] and vis1[6, 5]
    assert all("forward" not in l.__dict__ for l in layers), "wrapper not removed"
    after = [l.forward.__func__ if hasattr(l.forward, "__func__") else l.forward
             for l in layers]
    assert before == after
