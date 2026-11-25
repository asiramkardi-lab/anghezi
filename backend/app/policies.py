"""Real policy scoring: measure the actual cost of each KV-eviction policy by recomputing
next-token NLL over the fixed reference continuation with the policy's keeper tokens masked in.

Every number here is a genuine model measurement (no heuristics baked into the output).
"""
from __future__ import annotations

import numpy as np
import torch

from .oracle import (SINK, fwd, groups_by_len, k_budget, kv_to_legacy, legacy_to_cache,
                     select_important, topk_indices)


def _decode_nll_masked(model, ids, y, keep, m, batch_tokens=24000, logits_only=True):
    """Mask-only eviction on a full re-forward (cache-independent, correct for hybrid/sliding-window
    caches).  keep: 1D array of prompt positions retained.  Returns log-softmax [1, m, V] on the
    rows predicting y_0..y_{m-1}."""
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])    # y can be shorter than m (generation stopped at EOS early)
    S = torch.cat([ids, y], 1)                                   # [1, N+m]
    pos = torch.arange(N + m, device=dev)[None]
    keep = torch.as_tensor(np.asarray(keep), device=dev)
    mask = torch.ones(1, N + m, dtype=torch.long, device=dev)
    removed = ~torch.isin(torch.arange(N, device=dev), keep)
    mask[0, :N][removed] = 0
    out = fwd(model, keep=m + 1, input_ids=S, position_ids=pos,
              attention_mask=mask, use_cache=False)
    return torch.log_softmax(out.logits[:, :m].float(), -1)      # [1, m, V]


def _nll_from_lp(lp, y, m_eff):
    """Shared tail of both NLL paths: mean per-step NLL of the true continuation.

    lp: log-softmax [mm, V] over the rows predicting y_0..y_{mm-1}."""
    mm = lp.shape[0]                       # actual scored continuation length (may be < m)
    if mm < 2:
        # No scorable transition exists (generation stopped at EOS before the first
        # step): NLL is undefined.  Report 0 with no steps instead of averaging an
        # empty slice (which yielded NaN and poisoned every method row).
        return 0.0, np.zeros(0, dtype=np.float32)
    m_eff = min(int(m_eff), mm)
    steps = torch.arange(mm - 1, device=y.device)
    per_step = -lp[steps, y[0, : mm - 1]]
    # zero steps after m_eff (they come after reference EOS)
    per_step = per_step.clone()
    if m_eff < mm:
        per_step[m_eff - 1:] = 0.0
    n_valid = max(1, int(m_eff))
    return float(per_step[: n_valid - 1].mean()) if n_valid > 1 else float(per_step.mean()), \
        per_step.cpu().numpy()


@torch.no_grad()
def nll_for_policy(model, ids, y, keep, m, m_eff):
    """Mean per-step negative log-likelihood of the true continuation under the policy.

    keep: 1D array of prompt positions retained. Returns (nll_scalar, per_step_nll [m-1]).
    """
    lp = _decode_nll_masked(model, ids, y, np.asarray(keep), m)[0]
    return _nll_from_lp(lp, y, m_eff)


@torch.no_grad()
def nll_for_policy_native(model, ids, y, layer_keep, m, m_eff):
    """Native per-layer ΔNLL: EVERY layer is masked with its OWN keep set (§2.3).

    layer_keep: bool [L, N] per-decoder-layer prompt keep masks.  Unlike
    ``nll_for_policy`` (one global consensus keep set for all layers) this runs
    the model with per-layer 4-D masks via ``native_mask.per_layer_mask_context``:
    causal AND (layer's keep OR its sliding band), continuation columns and the
    diagonal always visible, cache/positions untouched.
    Returns (nll_scalar, per_step_nll) exactly like ``nll_for_policy``.
    """
    from .native_mask import layer_types_and_window, per_layer_mask_context

    dev = ids.device
    N = ids.shape[1]
    m = min(m, y.shape[1])
    S = torch.cat([ids, y], 1)
    T = S.shape[1]
    pos = torch.arange(T, device=dev)[None]
    layer_types, sw = layer_types_and_window(model)
    dtype = next(model.parameters()).dtype
    with per_layer_mask_context(model, [np.asarray(x) for x in layer_keep], T, N,
                                layer_types, sw, dtype, dev):
        out = fwd(model, keep=m + 1, input_ids=S, position_ids=pos,
                  attention_mask=None, use_cache=False)
    lp = torch.log_softmax(out.logits[:, :m].float(), -1)[0]
    return _nll_from_lp(lp, y, m_eff)


@torch.no_grad()
def attention_h2o_importance(model, ids) -> np.ndarray:
    """Real token importance via total attention RECEIVED across heads/layers (H2O-style).

    Sums, per cached key token, all attention mass directed at it (across heads and query
    positions) -> a 1-D per-token importance vector."""
    out = fwd(model, use_cache=False, output_attentions=True, input_ids=ids)
    total = torch.zeros(ids.shape[1], device=ids.device)
    for la in out.attentions:
        total = total + la[0].float().sum(dim=(0, 1))     # [T] received attention per key token
    imp = total.cpu().numpy()
    m = imp.max()
    if m > 0:
        imp = imp / m
    return imp


def _sim_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor affine quantization (KIVI-style) of a float tensor.
    Real quantize-then-dequantize round-trip: value -> q = round(x/scale)+zero,
    then x' = q*scale - zero.  The returned tensor carries the actual precision loss.
    """
    x = x.float()
    if bits >= 16:
        return x
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    lo, hi = x.min(), x.max()
    scale = max((hi - lo) / (qmax - qmin), 1e-12)
    zero = int(torch.round(-lo / scale).item())
    q = torch.round(x / scale + zero).clamp(qmin, qmax)
    return (q - zero) * scale


def _quantize_kv_cache(cache, bits: int):
    """Quantize the K and V tensors of a legacy cache in-place (real round-trip)."""
    try:
        from transformers import DynamicCache
        if hasattr(cache, "layers"):
            cache = cache.to_legacy_cache()
    except Exception:
        pass
    quant = []
    for k, v in cache:
        kk = _sim_quant(k, bits).to(k.dtype)
        vv = _sim_quant(v, bits).to(v.dtype)
        quant.append((kk, vv))
    return quant


@torch.no_grad()
def nll_for_quantized(model, ids, y, m, m_eff, bits: int, keep=None):
    """Real ΔNLL of a QUANTIZED KV cache (KIVI-style symmetric per-tensor).

    Measured by a single full forward over S = P||Y where (for bits<16) every layer's K/V
    projections are passed through a quantize->dequantize round-trip.  The reference NLL is
    the SAME forward with the hooks removed, so FP16 (no-op) has ΔNLL ≈ 0 by construction -
    this is the alignment self-check.  Logits are taken from rows N..N+m-1 (predicting
    y_0..y_{m-1}).  Returns (nll, delta_nll_vs_ref, per_step_nll).
    """
    dev = ids.device
    N = ids.shape[1]
    S = torch.cat([ids, y], 1)                                   # [1, N+m]
    L = S.shape[1]
    pos = torch.arange(L, device=dev)[None]

    def _fwd(quant: bool):
        handles = []
        if quant:
            for _name, mod in model.named_modules():
                for proj_name in ("k_proj", "v_proj"):
                    proj = getattr(mod, proj_name, None)
                    if proj is not None and isinstance(proj, torch.nn.Module):
                        def _hook(_mn, _inp, out):
                            return _sim_quant(out, bits).to(out.dtype)
                        handles.append(proj.register_forward_hook(_hook))
        try:
            out = model(S, position_ids=pos, use_cache=False)
            lg = out.logits.float()
        finally:
            for h in handles:
                try: h.remove()
                except Exception: pass
        # rows N..N+m-1 predict y_0..y_{m-1}
        rows = torch.log_softmax(lg[:, -m:], -1)                 # [1, m, V]
        steps = torch.arange(m - 1, device=y.device)
        return -rows[0][steps, y[0, :m - 1]]

    per_step = _fwd(quant=bits < 16)
    per_step_ref = _fwd(quant=False)
    if m_eff < m:
        per_step[m_eff - 1:] = 0.0
        per_step_ref[m_eff - 1:] = 0.0
    nv = max(1, int(m_eff))
    sel = slice(0, nv - 1) if nv > 1 else slice(0, max(1, nv))
    nll = float(per_step[sel].mean().item())
    nll_ref = float(per_step_ref[sel].mean().item())
    return nll, round(nll - nll_ref, 6), per_step.cpu().numpy()


def policy_name_and_keep(policy: str, imp_tok, h2o_imp, units, N, frac) -> tuple:
    if policy == "oracle":
        keep = select_important(imp_tok, units, N, frac, SINK)
    elif policy == "h2o":
        keep = select_important(h2o_imp, units, N, frac, SINK)
    elif policy == "position":
        # [v2 fix] was (N - arange(N)): that scores EARLY tokens highest, i.e. keeps the head, not the
        # recent tail. Recency = later token -> higher score.
        pos = np.arange(N).astype(float)
        keep = select_important(pos, units, N, frac, SINK)
    elif policy == "random":
        K = min(k_budget(N, frac), max(N - SINK, 1))
        rng = np.random.default_rng(0)
        cand = np.arange(SINK, N)
        keep = np.sort(rng.choice(cand, size=min(K, len(cand)), replace=False))
    elif policy == "streaming":            # sink tokens + most recent window
        K = k_budget(N, frac)
        head = np.arange(SINK)
        if N - K + SINK <= SINK:
            keep = head
        else:
            tail = np.arange(N - (K - SINK), N)
            keep = np.sort(np.unique(np.concatenate([head, tail])))
    else:
        raise ValueError(policy)
    return keep


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = np.union1d(a, b)
    if u.size == 0:
        return 0.0
    return float(np.intersect1d(a, b).size / u.size)


@torch.no_grad()
def score_policies(model, ids, y, m, m_eff, imp_tok, h2o_imp, units, N, frac,
                   policies=("oracle", "h2o", "position", "streaming", "random")):
    """Full real comparison: nll_ref, then ΔNLL for every policy + overlap vs oracle."""
    ref_keep = np.arange(N)
    nll_ref, _ = nll_for_policy(model, ids, y, ref_keep, m, m_eff)
    table = []
    for p in policies:
        keep = policy_name_and_keep(p, imp_tok, h2o_imp, units, N, frac)
        nll_p, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
        table.append({
            "policy": p, "nll": round(nll_p, 6), "delta_nll": round(nll_p - nll_ref, 6),
            "kept_fraction": round(float(len(keep)) / N, 3),
            "overlap_with_oracle": round(jaccard(keep, select_important(imp_tok, units, N, frac, SINK)), 3),
        })
    return {"nll_ref": round(nll_ref, 6), "policies": table}
