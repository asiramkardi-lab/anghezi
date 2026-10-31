"""Real per-token features (faithful port of old/newSunnet/4-features.py on the live model).

Builds the paper-style 5-dim *State* vector per token:
    x_i = (alpha_i, ||v_i||_2, sigma_i, H_i, pos_i)
        alpha_i  = attn/recv_all  : mean normalised received attention mass   (e.g. 0.25 means avg)
        ||v_i||2 = norm/v_mean    : mean V-norm over heads & global layers     (e.g. 5.0)
        sigma_i  = attn/head_var  : variance of received attention across heads
        H_i      = attn/ent       : attention-weighted entropy of recent queries (H low => focused)
        pos_i    = pos/rel        : normalised position in [0,1]               (i=50 in 100 => 0.5)
plus the full feature matrix (per-layer attention, KV norms, positional, lexical, prediction).
Everything is measured on a real forward pass; nothing synthesised.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .oracle import fwd, kv_to_legacy


def layer_stats(A: torch.Tensor, win: int, ent_win: int):
    """Attention statistics for one layer, A:[H,N,N] (rows = queries)."""
    H, N, _ = A.shape
    denom = torch.arange(N, 0, -1, device=A.device, dtype=A.dtype)
    recv = A.sum(1)                                          # [H,N] received mass
    recv_mean = recv / denom                                 # normalised by #queries that can see it
    w = min(win, N)
    win_mean = A[:, N - w:, :].sum(1) / w
    ent_q = -(A * torch.log(A.clamp_min(1e-12))).sum(-1)     # [H,N]
    w2 = min(ent_win, N)
    Aw = A[:, N - w2:, :]
    ent_i = (Aw * ent_q[:, N - w2:, None]).sum(1) / (Aw.sum(1) + 1e-9)
    return recv, recv_mean, win_mean, ent_i


@torch.no_grad()
def token_features(model, tok, ids, win: int = 16, ent_win: int = 64, hid_layer: int | None = None):
    """Full per-token feature matrix X, hidden states H, names (same layout as 4-features.py)."""
    N = ids.shape[1]
    out = fwd(model, use_cache=True, output_attentions=True,
              output_hidden_states=True, input_ids=ids)
    L = len(out.attentions)
    cols: List[Tuple[str, torch.Tensor]] = []
    h2o = rec_all = win_all = ent_all = hvar = 0.0
    for l in range(L):
        A = out.attentions[l][0].float()
        recv, recv_mean, win_mean, ent_i = layer_stats(A, win, ent_win)
        cols += [
            (f"attn/recv_mean_l{l}", recv_mean.mean(0)),
            (f"attn/recv_max_l{l}", recv_mean.max(0).values),
            (f"attn/recv_std_l{l}", recv_mean.std(0, unbiased=False)),
            (f"attn/win_mean_l{l}", win_mean.mean(0)),
            (f"attn/win_max_l{l}", win_mean.max(0).values),
            (f"attn/win_std_l{l}", win_mean.std(0, unbiased=False)),
            (f"attn/ent_l{l}", ent_i.mean(0)),
        ]
        h2o += recv.mean(0) / L
        rec_all += recv_mean.mean(0) / L
        win_all += win_mean.mean(0) / L
        ent_all += ent_i.mean(0) / L
        hvar += recv_mean.var(0, unbiased=False) / L
    cols += [("attn/h2o", h2o), ("attn/recv_all", rec_all), ("attn/win", win_all),
             ("attn/ent", ent_all), ("attn/head_var", hvar)]

    legacy = kv_to_legacy(out.past_key_values)
    norm_layers = [l for l, (k, v) in enumerate(legacy) if getattr(k, "shape", None) and k.shape[2] == N]
    vs, ks = [], []
    for l in norm_layers:
        k, v = legacy[l]
        vn = v[0].float().norm(dim=-1).mean(0)
        kn = k[0].float().norm(dim=-1).mean(0)
        cols += [(f"norm/v_l{l}", vn), (f"norm/k_l{l}", kn)]
        vs.append(vn); ks.append(kn)
    if vs:
        cols += [("norm/v_mean", torch.stack(vs).mean(0)), ("norm/k_mean", torch.stack(ks).mean(0))]

    dev = ids.device
    pos = torch.arange(N, device=dev, dtype=torch.float32)
    cols += [("pos/i", pos), ("pos/from_end", (N - 1) - pos),
             ("pos/rel", pos / max(N - 1, 1)), ("pos/N", torch.full((N,), float(N), device=dev)),
             ("pos/is_sink", (pos < 4).float())]

    toks = tok.convert_ids_to_tokens(ids[0].tolist())
    cnt = Counter(ids[0].tolist())
    cols += [
        ("lex/word_start", torch.tensor([float(t.startswith("\u0120")) for t in toks], device=dev)),
        ("lex/punct", torch.tensor([float(not any(ch.isalnum() for ch in t)) for t in toks], device=dev)),
        ("lex/digit", torch.tensor([float(any(ch.isdigit() for ch in t)) for t in toks], device=dev)),
        ("lex/count", torch.tensor([float(cnt[i]) for i in ids[0].tolist()], device=dev)),
    ]

    lp = F.log_softmax(out.logits[0].float(), -1)
    sur = torch.zeros(N, device=dev); pe = torch.zeros(N, device=dev)
    if N > 1:
        sur[1:] = -lp[:-1].gather(1, ids[0, 1:, None])[:, 0]
        pe[1:] = -(lp[:-1].exp() * lp[:-1]).sum(-1)
    hs = out.hidden_states[hid_layer if hid_layer is not None else len(out.hidden_states) // 2][0].float()
    cols += [("model/surprisal", sur), ("model/pred_ent", pe),
             ("model/cos_last", F.cosine_similarity(hs, hs[-1:], dim=-1))]

    names = [n for n, _ in cols]
    X = torch.stack([t for _, t in cols], 1).cpu().numpy().astype(np.float32)
    return X, hs.cpu().numpy().astype(np.float16), names, out, L, norm_layers


@torch.no_grad()
def future_attention(model, ids, y_ids) -> np.ndarray:
    """Future-attention label: attention by generated-y queries toward each prompt token (Foresight style)."""
    N, m = ids.shape[1], y_ids.shape[1]
    out = fwd(model, input_ids=torch.cat([ids, y_ids], 1), output_attentions=True)
    L = len(out.attentions)
    f = torch.zeros(N, device=ids.device)
    for l in range(L):
        A = out.attentions[l][0].float().mean(0)
        f += A[N - 1: N + m - 1, :N].sum(0) / max(1, L)
    return f.cpu().numpy()


def state5(X: np.ndarray, names: List[str], N: int, L: int) -> dict:
    """Reduce the full matrix to the paper 5-dim State vector for every token."""
    col = {n: X[:, i] for i, n in enumerate(names)}
    def g(*keys):
        for k in keys:
            if k in col:
                return col[k]
        raise KeyError(keys)
    return {
        "alpha": [round(float(x), 6) for x in col["attn/recv_all"]],
        "vnorm": [round(float(x), 6) for x in col["norm/v_mean"]] if "norm/v_mean" in col else None,
        "sigma": [round(float(x), 6) for x in col["attn/head_var"]],
        "entropy": [round(float(x), 6) for x in col["attn/ent"]],
        "position": [round(float(x), 6) for x in col["pos/rel"]],
        "names": ["alpha_i", "||v_i||2", "sigma_i", "H_i", "pos_i"],
    }


def run_state_features(model, tok, ids, imp_raw: List[float] = None,
                       y_ids=None) -> dict:
    """Everything the 'State' tab needs, measured on the real model."""
    X, H, names, out, L, norm_layers = token_features(model, tok, ids)
    N = ids.shape[1]
    s5 = state5(X, names, N, L)
    feat_vals = {n: [round(float(x), 6) for x in X[:, i]] for i, n in enumerate(names)}
    # correlations of each (real) feature vs the (real) oracle importance
    corr = {}
    if imp_raw and len(imp_raw) == N:
        imp = np.asarray(imp_raw, dtype=float)
        from scipy.stats import spearmanr
        for i, n in enumerate(names):
            v = X[:, i]
            if np.std(v) < 1e-12:
                continue
            try:
                r, p = spearmanr(v, imp)
                if not np.isnan(r):
                    corr[n] = [round(float(r), 4), round(float(p), 5)]
            except Exception:
                continue
    fattn = None
    if y_ids is not None:
        try:
            fattn = [float(x) for x in future_attention(model, ids, y_ids)]
            # also correlate fattn with oracle importance (validity signal for Foresight-style labels)
            if imp_raw and len(imp_raw) == N:
                from scipy.stats import spearmanr
                r, p = spearmanr(np.asarray(imp_raw), np.asarray(fattn))
                corr["future_attention"] = [round(float(r), 4), round(float(p), 5)]
        except Exception:
            pass
    return {
        "N": N, "n_layers": L, "n_features": len(names),
        "state5": s5, "feature_values": feat_vals, "names": names,
        "correlations": corr, "future_attention": fattn,
        "norm_layers": norm_layers, "n_global_layers": len(norm_layers),
        "device": config.DEVICE,
    }
