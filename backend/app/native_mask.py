"""Native per-layer attention masks for the eviction probe (review round-6, §2.3).

The published matrix measures every eviction method with ONE global keep set
(multi-layer consensus) applied to every layer -- a voting aggregation.  The
methods themselves, however, are defined PER LAYER: each layer evicts its own
tokens (and PyramidKV/AdaKV even give each layer a different budget).  This
module implements the native semantics so the gap can be MEASURED instead of
assumed:

  * every decoder layer keeps the FULL cache and the original positions
    (mask-only intervention, same protocol as `policies._decode_nll_masked`);
  * layer l's attention mask = causal AND (its own keep set OR the query-local
    sliding band, if layer l is a sliding-attention layer);
  * continuation columns (the scored answer tokens) are always visible --
    the intervention only ever prunes PROMPT key columns.

Verified against the installed transformers 5.20 source (see also
`/memories` notes): `Gemma3TextModel.forward` passes each layer its slot mask
by keyword (`attention_mask=causal_mask_mapping[layer_types[i]]`,
modeling_gemma3.py:552-556), and a 4-D [B,1,T,T] mask is used verbatim
(masking_utils.py:797).  Replacing the keyword per decoder layer is therefore
the minimal native path; the dict-of-two-slots trick cannot express per-layer
budgets.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


def layer_types_and_window(model) -> tuple[list[str], Optional[int]]:
    """Per-layer attention types + sliding window size, from the model config.

    Works for Gemma3 (composite config: text_config.layer_types). Falls back to
    all-"full_attention" with window None for families without the fields.
    """
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    layer_types = getattr(text_cfg, "layer_types", None) if text_cfg is not None else None
    window = getattr(text_cfg, "sliding_window", None) if text_cfg is not None else None
    n = len(find_decoder_layers(model))
    if not layer_types:
        layer_types = ["full_attention"] * n
    return list(layer_types), (int(window) if window else None)


def find_decoder_layers(model) -> list[nn.Module]:
    """The TEXT decoder-layer ModuleList.

    Multimodal stacks (Gemma3) expose a vision tower whose encoder blocks also
    own attention; the candidates are disambiguated by class name
    ("DecoderLayer") and, failing that, by the text config's layer count.
    """
    text_n = None
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if text_cfg is not None:
        text_n = getattr(text_cfg, "num_hidden_layers", None)
    candidates = [m for m in model.modules()
                  if isinstance(m, nn.ModuleList) and len(m)
                  and any(hasattr(x, a) for x in m for a in ("self_attn", "attention"))]
    for m in candidates:
        if "decoderlayer" in type(m[0]).__name__.lower() and (text_n is None or len(m) == text_n):
            return list(m)
    for m in candidates:
        if text_n is not None and len(m) == text_n:
            return list(m)
    if not candidates:
        raise RuntimeError("no decoder-layer ModuleList found on model")
    return list(candidates[0])


def build_native_4d_mask(keep_l, T: int, N: int, *, sliding: bool,
                         window: Optional[int], dtype: torch.dtype,
                         device: torch.device) -> torch.Tensor:
    """Additive [1,(1|H),T,T] mask for ONE layer.

    keep_l: bool[N] (shared across heads) OR bool[H,N] (per head) -- which
    PROMPT key columns layer l retains.
    visible[i,j] = (j <= i) AND ( keep_l[j] | sliding_band(i,j) | j >= N | j == i )
    Continuation columns (j >= N) are always visible; the diagonal is always
    visible so no softmax row can be all-masked.
    """
    keep = torch.as_tensor(np.asarray(keep_l, dtype=bool), device=device)
    per_head = keep.ndim == 2                       # (H, N)
    ar = torch.arange(T, device=device)
    col_allow = torch.zeros(keep.shape[:-1] + (T,), dtype=torch.bool, device=device)
    col_allow[..., :N] = keep                       # prompt columns: layer's keep set
    col_allow[..., N:] = True                       # continuation always visible
    causal = (ar[None, :] <= ar[:, None])           # [T,T]
    vis = causal & col_allow[..., None, :]          # broadcast over query rows
    if sliding and window:
        band = (ar[:, None] - ar[None, :]) < int(window)   # query-local sliding band
        vis = causal & (col_allow[..., None, :] | band)
    vis = vis | (ar[:, None] == ar[None, :])        # diagonal survives (no empty row)
    m = torch.zeros(vis.shape[-2:], dtype=dtype, device=device)
    m = m.expand(vis.shape).clone()
    m[~vis] = torch.finfo(dtype).min
    return m.unsqueeze(0) if per_head else m[None, None]


@contextmanager
def per_layer_mask_context(model, layer_keep: Sequence[np.ndarray], T: int, N: int,
                           layer_types: Sequence[str], sliding_window: Optional[int],
                           dtype: torch.dtype, device: torch.device) -> Iterator[None]:
    """Install per-decoder-layer native masks for the duration of the block.

    Wraps each layer's forward to overwrite the `attention_mask` keyword with
    that layer's 4-D native mask; restores the original methods on exit.
    Entries of layer_keep may be bool[N] (token-level) or bool[H,N] (per head).
    """
    layers = find_decoder_layers(model)
    if len(layer_keep) != len(layers):
        raise ValueError(f"got {len(layer_keep)} masks for {len(layers)} layers")
    masks = [
        build_native_4d_mask(layer_keep[li], T, N,
                             sliding=(layer_types[li] == "sliding_attention"),
                             window=sliding_window, dtype=dtype, device=device)
        for li in range(len(layers))
    ]
    originals = []
    for li, layer in enumerate(layers):
        originals.append(layer.forward)

        def make(orig=layer.forward, mask=masks[li]):
            def forward(*args, **kwargs):
                kwargs["attention_mask"] = mask
                return orig(*args, **kwargs)
            return forward
        layer.forward = make()
    try:
        yield
    finally:
        # remove the instance-level wrappers so the class methods apply again
        for layer in layers:
            layer.__dict__.pop("forward", None)
