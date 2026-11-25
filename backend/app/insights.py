"""Real deep-insights: extract genuine per-token features from a single forward pass (attention
received per layer, predictive entropy, surprisal, cosine-to-final, positional) and compute real
correlations against the oracle-measured importance. Nothing synthesized.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch

from .oracle import fwd


def _entropy(p: np.ndarray) -> float:
    p = np.clip(p, 1e-30, 1.0)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p / s
    return float(-(p * np.log(p)).sum())


@torch.no_grad()
def extract_features(model, ids, imp_raw, metric: str = "spearman") -> dict:
    dev = ids.device
    N = ids.shape[1]
    out = fwd(model, use_cache=False, output_attentions=True,
              output_hidden_states=True, input_ids=ids)
    logits = out.logits[0].float()                              # [N, V]
    attns = out.attentions                                      # tuple over layers [B,H,T,T]
    hiddens = [h[0].float() for h in out.hidden_states]

    lp = torch.log_softmax(logits, -1)
    probs = lp.exp().cpu().numpy()
    x_ent = np.array([_entropy(probs[i]) for i in range(N)])
    x_surp = np.zeros(N)
    for i in range(N - 1):
        x_surp[i] = float(-lp[i, ids[0, i + 1]].item())

    last_h = hiddens[-1][-1]
    cos_last = torch.nn.functional.cosine_similarity(
        hiddens[-1], last_h[None].expand(N, -1), dim=-1).cpu().numpy()

    attn_layers = []
    h2o = np.zeros(N)
    for l, a in enumerate(attns):
        a = a[0].float().cpu().numpy()                          # [H,T,T]
        recv = a.sum(0).sum(0)                                  # received mass per key token
        ent = np.array([_entropy(np.clip(a[:, :, j].sum(0), 1e-30, None))
                        if a[:, :, j].sum() > 0 else 0.0 for j in range(N)])
        attn_layers.append({"layer": l,
                            "recv_mean": float(recv.mean()), "recv_max": float(recv.max()),
                            "recv_std": float(recv.std()), "entropy": float(ent.mean())})
        h2o += a.sum(0).sum(0)

    pos = np.arange(N).astype(float)
    feat = {
        "attention_received": h2o,
        "attention_entropy": np.array([attn_layers[l]["entropy"] for l in range(len(attn_layers))]),
        "prediction_entropy": x_ent,
        "surprisal": x_surp,
        "cosine_to_last_token": cos_last,
        "position": pos,
        "position_from_end": (N - 1 - pos).astype(float),
        "position_relative": (pos / max(N - 1, 1)).astype(float),
        "is_sink": (pos < 4).astype(float),
    }

    from scipy.stats import pearsonr, spearmanr
    imp = np.asarray(imp_raw, dtype=float)
    rows = []
    for name, v in feat.items():
        v = np.asarray(v, dtype=float)
        if v.shape[0] != N or np.allclose(v, v[0]):
            continue
        r, p = (pearsonr(v, imp) if metric == "pearson" else spearmanr(v, imp))
        if math.isnan(r):
            continue
        rows.append({"feature": name, "corr": round(float(r), 4), "p": round(float(p), 5)})
    rows.sort(key=lambda x: -abs(x["corr"]))

    return {
        "n_tokens": N,
        "correlations": rows,
        "n_features": len(rows),
        "per_layer_attention": attn_layers,
        "feature_values": {k: [round(float(x), 5) for x in np.asarray(v, dtype=float).tolist()]
                           for k, v in feat.items()},
        "metric": metric,
    }


def lexical_features(tokens_text: List[str], N: int) -> dict:
    """Cheap real lexical features from decoded token strings (used by the UI layer)."""
    wstart = np.zeros(N); punct = np.zeros(N); digit = np.zeros(N)
    for i, t in enumerate(tokens_text[:N]):
        s = t.lstrip(" ")
        if s:
            wstart[i] = 1.0 if (i == 0 or not tokens_text[i - 1].strip()) else 0.0
        if any(c in t for c in ".,;:!?()[]{}«»\"'`"):
            punct[i] = 1.0
        if any(c.isdigit() for c in t):
            digit[i] = 1.0
    return {"word_start": wstart.tolist(), "punctuation": punct.tolist(), "digit": digit.tolist()}


def run_insights(params: dict) -> dict:
    """Compute the real oracle on one sample, extract real features, real correlations."""
    import torch
    from . import config
    from .engine import ModelManager, OracleParams

    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    model, tok = ModelManager.get(p.model_id)
    model.to(torch.device(config.DEVICE))

    from .engine import _load_custom_or_dataset, run_oracle_raw
    sample, text, prompt_text, _n = _load_custom_or_dataset(p, tok)
    enc = tok(prompt_text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"].to(torch.device(config.DEVICE))
    N = ids.shape[1]
    if N > 1024:
        ids = ids[:, :1024]; N = ids.shape[1]

    full = run_oracle_raw(model, tok, text, sample.get("answer") or "", p)
    feats = extract_features(model, ids, full["imp_raw"], params.get("corr_metric", "spearman"))
    lex = lexical_features(full["tokens"], N)
    feats["feature_values"].update({k: [float(x) for x in v] for k, v in lex.items()})
    feats.update({
        "tokens_text": full["tokens"], "imp_raw": full["imp_raw"],
        "model_id": p.model_id, "dataset": sample["dataset"],
        "row_idx": sample.get("row_idx"), "oracle_kept": full["oracle_kept"],
        "n_tokens": N,
    })
    return feats
