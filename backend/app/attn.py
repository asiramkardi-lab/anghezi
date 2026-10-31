"""Real per-layer / per-head attention inspection for the 'Layers & Heads' tab.

For one prompt we forward the real model (eager attention) and expose:
  - summary per layer: mean/max received attention, entropy, sink/local mass
  - per head: received-attention vector, top key tokens, entropy
  - downsampled attention matrices [N' x N'] (block-averaged) to render heatmaps
  - h2o-style per-token importance from real matrices (sum over heads+layers)
Nothing is synthesized - everything is read off the model's own attention matrices.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from . import config
from .oracle import fwd


@torch.no_grad()
def attention_maps(params: dict) -> dict:
    from .engine import ModelManager, _load_custom_or_dataset, OracleParams

    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    model, tok = ModelManager.get(p.model_id)
    model.to(torch.device(config.DEVICE))
    dev = torch.device(config.DEVICE)

    sample, text, prompt_text, _ = _load_custom_or_dataset(p, tok)
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)
    N = ids.shape[1]
    max_n = int(params.get("max_tokens", 512))
    if N > max_n:
        ids = ids[:, :max_n]
        N = ids.shape[1]

    out = fwd(model, use_cache=False, output_attentions=True, input_ids=ids)
    L = len(out.attentions)
    tokens_txt = [tok.decode([t]) for t in ids[0].tolist()]

    # determine a block size so the matrix is at most ~128 x 128 in the response
    block = max(1, int(np.ceil(N / 128)))
    M = int(np.ceil(N / block))

    layers = []
    total = None
    for l in range(L):
        A = out.attentions[l][0].float()                      # [H,N,N]
        H = A.shape[0]
        recv = A.sum(1)                                       # [H,N] received mass (row-summed)
        recv_mean = recv / torch.arange(N, 0, -1, device=dev)
        ent = -(A * torch.log(A.clamp_min(1e-12))).sum(-1).mean(0)   # mean over heads, per key
        sink = recv[:, :4].sum(-1) / recv.sum(-1)
        # per-head stats
        heads = []
        for h in range(min(H, 16)):
            head_recv = recv_mean[h].cpu().numpy()
            top_keys = np.argsort(-head_recv)[:12].tolist()
            he = float(-(A[h] * torch.log(A[h].clamp_min(1e-12))).sum(-1).mean())
            heads.append({"head": h,
                          "recv_mean": round(float(head_recv.mean()), 5),
                          "entropy": round(he, 4),
                          "top_keys": [{"idx": int(k), "tok": tokens_txt[k],
                                        "val": round(float(head_recv[k]), 5)} for k in top_keys[:8] if k < len(tokens_txt)]})
        # downsampled matrix (block-mean)
        Ac = A.cpu().numpy()
        mat = np.zeros((M, M), dtype=np.float32)
        for i in range(M):
            for j in range(M):
                ii = slice(i * block, min((i + 1) * block, N))
                jj = slice(j * block, min((j + 1) * block, N))
                mat[i, j] = Ac[:, ii, jj].mean()
        layers.append({
            "layer": l, "heads": H,
            "recv_mean": round(float(recv.mean().cpu()), 5),
            "recv_max": round(float(recv.max().cpu()), 5),
            "entropy": round(float(ent.mean().cpu()), 4),
            "sink_frac": round(float(sink.mean().cpu()), 4),
            "per_head": heads,
            "matrix": [[round(float(v), 6) for v in row] for row in mat],
            "matrix_res": {"rows": M, "cols": M, "block": block},
        })
        if total is None:
            total = recv.mean(0) / L
        else:
            total = total + recv.mean(0) / L

    importance = [round(float(x.cpu()), 5) for x in total[torch.arange(N)]]

    # Global Importance Map: rank whole layers by aggregate attention-head
    # importance for the selected eviction method (reuses the captured attention;
    # one extra rotary-hook forward for real Q/K).
    method = params.get("method", "h2o")
    try:
        frac = float(params.get("frac", 0.2))
    except (TypeError, ValueError):
        frac = 0.2
    try:
        from . import kv_bridge
        gim = kv_bridge.global_importance_map(
            model, ids, out.attentions, method, N, frac=frac)
    except Exception as exc:
        gim = {"method": method, "kq_source": "error", "layers": [], "ranked": [],
               "error": f"{type(exc).__name__}: {exc}"}

    return {
        "model_id": p.model_id, "dataset": sample["dataset"], "row_idx": sample.get("row_idx"),
        "N": N, "n_layers": L, "block": block,
        "tokens": tokens_txt,
        "layers": layers,
        "token_attribution": importance,
        "global_importance": gim,
        "device": config.DEVICE,
    }
