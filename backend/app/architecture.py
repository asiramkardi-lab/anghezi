"""Real KV-cache architecture inspector: real model config + measured cache layout + memory math."""
from __future__ import annotations

import re
from typing import Dict, Optional

import torch

from . import config
from .models_store import _local_config


def model_architecture(model_id: str) -> dict:
    meta = {"model_id": model_id}
    cfg = _local_config(model_id)
    if cfg is None:
        from .models_store import _from_hub
        hub = _from_hub(model_id)
        cfg = hub or {}
    tc = cfg.get("text_config") or cfg
    n_heads = tc.get("num_attention_heads") or tc.get("n_head")
    n_kv = tc.get("num_key_value_heads")
    n_layers = tc.get("num_hidden_layers") or tc.get("n_layer") or tc.get("num_layers")
    head_dim = tc.get("head_dim")
    hidden = tc.get("hidden_size") or tc.get("n_embd")
    inter = tc.get("intermediate_size")
    n_heads = int(n_heads) if n_heads else None
    n_kv = int(n_kv) if n_kv else None
    n_layers = int(n_layers) if n_layers else None
    head_dim = int(head_dim) if head_dim else (hidden // n_heads if hidden and n_heads else None)
    dtype = getattr(torch, config.DTYPE)
    dt_bytes = dtype.itemsize if hasattr(dtype, "itemsize") else 2

    # KV bytes per token = 2 (K,V) * layers * kv_heads * head_dim * dtype_size
    kv_bytes_per_token = None
    if n_layers and n_kv and head_dim:
        kv_bytes_per_token = 2 * n_layers * n_kv * head_dim * dt_bytes

    # parameter estimate (transformer block only, causal) - real arithmetic from config
    params_est = None
    if n_layers and hidden and inter:
        params_est = (n_layers * (4 * hidden * hidden + 3 * hidden * inter) * 2) / 1e9  # ~decoder-only

    return {
        "model_id": model_id,
        "model_type": tc.get("model_type") or cfg.get("model_type"),
        "architectures": tc.get("architectures") or cfg.get("architectures"),
        "num_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_kv_heads": n_kv,
        "gqa_ratio": (round(n_heads / n_kv, 2) if (n_heads and n_kv and n_kv > 0 and n_heads >= n_kv) else 1),
        "attention_type": ("GQA" if (n_kv and n_heads and n_kv < n_heads)
                           else "MHA" if (n_kv and n_heads and n_kv == n_heads)
                           else "unknown"),
        "head_dim": head_dim,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "vocab_size": (tc.get("vocab_size") or cfg.get("vocab_size")),
        "context_length": (tc.get("max_position_embeddings") or cfg.get("max_position_embeddings")
                           or tc.get("n_positions")),
        "rope_theta": tc.get("rope_theta") or cfg.get("rope_theta"),
        "rope_scaling": tc.get("rope_scaling") or cfg.get("rope_scaling"),
        "sliding_window": tc.get("sliding_window") or cfg.get("sliding_window"),
        "layers_sliding_window": (cfg.get("layers_block_type") or tc.get("layers_block_type")
                                  or cfg.get("layers_block_type")),
        "dtype": config.DTYPE,
        "dtype_bytes": dt_bytes,
        "kv_bytes_per_token": kv_bytes_per_token,
        "kv_mb_for_1k_tokens": (round(kv_bytes_per_token * 1000 / 1e6, 3) if kv_bytes_per_token else None),
        "params_est_b": round(params_est, 2) if params_est else None,
        "cached": config.HF_HUB_CACHE.joinpath("models--" + model_id.replace("/", "--")).exists(),
        "hf_url": f"https://huggingface.co/{model_id}",
    }


def live_cache_measure(model, ids) -> dict:
    """Measure the ACTUAL cache layout produced by a real forward on the loaded model."""
    try:
        out = model(ids, use_cache=True, attention_mask=torch.ones_like(ids))
        layers = out.past_key_values.layers if hasattr(out.past_key_values, "layers") else []
        layer_types = [type(l).__name__ for l in layers]
        shapes = {}
        for i, l in enumerate(layers[:1]):
            k = getattr(l, "keys", None) or getattr(l, "key_cache", None)
            if k is not None:
                shapes[f"layer{i}_k"] = [int(x) for x in k.shape]
                shapes[f"layer{i}_v"] = [int(x) for x in
                                         (getattr(l, "values", None) or getattr(l, "value_cache", None)).shape]
        return {"layers_total": len(layers), "layer_types": layer_types, "k_shapes": shapes}
    except Exception as exc:
        return {"error": str(exc)}
