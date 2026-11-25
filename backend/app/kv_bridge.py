"""kv_bridge: run the 21-method kv_bench_v2 eviction zoo on the REAL model.

This is the missing link between the old standalone ``kv_bench_v2`` harness (which
only scored each method per-layer against a *proxy* oracle) and this backend's
stronger, real measurement surface (mask-only re-forward -> true dNLL).

What it does, all from ONE forward pass of the real model:
  1. Capture the model's TRUE per-layer attention  (``output_attentions=True``)
     AND the TRUE post-RoPE query/key vectors (monkeypatch the model's own
     ``apply_rotary_pos_emb`` so we read them back after rotation is applied).
  2. For every registered kv method, run ``select_keep_mask`` on EVERY layer's
     real ``LayerContext`` (genuine per-layer logic, real attention + real Q/K).
  3. Aggregate the per-layer keep masks into one global keep set = the **union**
     (the physical KV-cache footprint: a position stays in memory if ANY layer
     kept it), then measure its TRUE dNLL with the existing ``nll_for_policy``.

No synthetic constants. Every number is a genuine model measurement. The Q/K
source is recorded per run ("real" when reconstructed exactly, "proxy" for a
non-gemma model where the rotary hook is unavailable) so a silent fallback is
never possible.
"""
from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
import torch

from . import config
from .oracle import SINK, k_budget
from .policies import nll_for_policy


# --------------------------------------------------------------------------- real capture
def _apply_rotary_hook(model):
    """Return (install, uninstall) for a hook on the model's post-RoPE Q/K.

    For gemma-3 (the default app model) we patch the exact function the forward
    uses to rotate Q/K, and stash each layer's post-rotation Q/K.  For any other
    model family we return a no-op installer (kq_source falls back to "proxy")."""
    state = {"on": False, "out": [], "orig": None, "mod": None, "fn": None}

    def install():
        try:
            from transformers.models.gemma3 import modeling_gemma3 as mod
        except Exception:
            return False
        fn = getattr(mod, "apply_rotary_pos_emb", None)
        if fn is None:
            return False
        orig = fn
        state["out"] = []                      # fresh buffer per capture
        cap = state["out"]

        def wrapper(q, k, cos, sin, unsqueeze_dim=1):
            oq, ok = orig(q, k, cos, sin)
            cap.append((oq.detach(), ok.detach()))
            return oq, ok

        mod.apply_rotary_pos_emb = wrapper
        state.update(on=True, orig=orig, mod=mod, fn=fn)
        return True

    def uninstall():
        # restore the original function; KEEP state["out"] so the caller can
        # read the captured tensors after the forward returns.
        if state["on"] and state["mod"] is not None:
            state["mod"].apply_rotary_pos_emb = state["orig"]
            state["on"] = False

    return install, uninstall, state


@torch.no_grad()
def capture_model_state(model, ids):
    """One forward -> (attentions, per-layer post-RoPE Q/K, kq_source).

    attentions : tuple of (B,H,S,S) per layer (as the model emits, bf16/fp16)
    qk         : list of (q (B,H,S,hd), k (B,H,S,hd)) per layer, post-RoPE
    kq_source  : "real" if the rotary hook engaged, else "proxy"
    """
    dev = ids.device
    install, uninstall, state = _apply_rotary_hook(model)
    hooked = install()
    model.eval()
    try:
        out = model(ids.to(dev), use_cache=False, output_attentions=True)
    finally:
        uninstall()

    attentions = out.attentions
    n_layers = len(attentions)
    qk: List[Optional[tuple]] = []
    # The rotary hook only exists for gemma-style models; on other families it
    # installs (the module imports fine) but never fires, leaving the buffer
    # empty. Fall back to the documented proxy path whenever capture is short.
    if hooked and len(state["out"]) >= n_layers:
        for li in range(n_layers):
            q, k = state["out"][li]
            qk.append((q.float().cpu(), k.float().cpu()))
        src = "real"
    else:
        for _ in range(n_layers):
            qk.append(None)
        src = "proxy"
    return attentions, qk, src


def _attn_to_numpy(att_t):
    """(B,H,S,S) bf16/fp16 -> (H,S,S) float32, rows 0..S-1, cols 0..S-1 (causal as emitted)."""
    a = att_t[0].float().cpu().numpy()
    return a


def _minmax(v: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0,1]; all-equal -> zeros (degenerate, e.g. full_kv)."""
    v = np.asarray(v, dtype=np.float64)
    hi, lo = v.max(), v.min()
    if hi - lo < 1e-12:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def keep_mask_arr(N: int, keep) -> np.ndarray:
    """bool (N,) keep mask from an index array (or an existing bool mask)."""
    keep = np.asarray(keep)
    m = np.zeros(N, dtype=bool)
    if keep.dtype == bool:
        m[:keep.shape[0]] = keep[:N]
    else:
        m[keep.astype(int)] = True
    return m


# --------------------------------------------------------------------------- per-layer ctx
def _head_dim_of(model) -> int:
    """Head dim from config; needed for the zero-filled proxy K/Q so key-based
    methods (palu/kivi/quest/...) see the real geometry instead of D=0."""
    cfg = getattr(model, "config", None)
    hd = getattr(cfg, "head_dim", None) if cfg is not None else None
    if not hd and cfg is not None:
        hs = getattr(cfg, "hidden_size", None)
        nh = getattr(cfg, "num_attention_heads", None)
        if hs and nh:
            hd = int(hs) // int(nh)
    return int(hd or 64)


def _build_ctx(seq_len, num_heads, head_dim, attn, q, k, budget, li, num_layers,
               sink_tokens, observation_window, aux=None):
    from .kv_methods.base import LayerContext
    # broadcast KV heads to query heads (GQA) so every query head has its own K,
    # matching what the model's forward expands each kv head to its group.
    if q is not None and k is not None and q.shape[1] != k.shape[1]:
        nq, nk = q.shape[1], k.shape[1]
        if nq % nk == 0:
            k = k.repeat_interleave(nq // nk, dim=1)
    hd = (q.shape[-1] if q is not None else head_dim)
    return LayerContext(
        seq_len=seq_len, num_heads=num_heads, head_dim=int(hd),
        keys=k[0].numpy() if k is not None else np.zeros((num_heads, seq_len, hd), np.float32),
        queries=q[0].numpy() if q is not None else np.zeros((num_heads, seq_len, hd), np.float32),
        attn=attn, budget=budget, sink_tokens=sink_tokens,
        observation_window=observation_window, layer_idx=li, num_layers=num_layers,
        rng=np.random.default_rng(1234), aux=aux or {},
    )


# --------------------------------------------------------------------------- global importance map (per-layer)
@torch.no_grad()
def global_importance_map(model, ids, attentions, method: str, N: int,
                          frac: float = 0.2, sink_tokens: int = SINK,
                          observation_window: int = 32) -> dict:
    """Bird's-eye view: rank whole model LAYERS by their aggregate attention-head
    importance for ONE selected eviction method.

    A layer's importance is built from two signals that genuinely differ by depth
    (raw received-attention mass is ~uniform because each softmax row sums to 1):
      * focus  -- how peaked/concentrated each head's attention is. Lower entropy
        and a larger single-token (top-1) share mean the head locks onto a few
        keys -> it carries more structure and is more valuable to the cache.
        (Early layers are usually self/local-focused, later layers broader.)
      * method -- how much of the selected method's own kept set this layer's
        heads select (per-head keep vote) -> how much of the retained cache this
        depth contributes.
    Per head: focus = 0.5 * (1 - normalized_entropy) + 0.5 * top1_mass  in [0,1].
    Per layer: mean / median / spread of the per-head focus + per-head keep counts.
    Layers are ranked by the aggregate mean focus.
    """
    from .kv_methods import get_method, available_methods
    if method not in available_methods():
        method = "h2o"
    meth = get_method(method)
    n_layers = len(attentions)
    budget = max(1, int(round(N * max(0.05, min(0.95, frac)))))
    if n_layers == 0:
        return {"method": method, "kq_source": "none", "layers": [], "ranked": []}

    # Real post-RoPE Q/K per layer (one hooked forward); proxy if no rotary hook.
    try:
        _a, qk, kq_source = capture_model_state(model, ids)
    except Exception:
        qk, kq_source = [None] * n_layers, "proxy"

    logN = float(np.log(max(2, N)))
    layers_out = []
    proxy_hd = _head_dim_of(model)
    for li in range(n_layers):
        attn = _attn_to_numpy(attentions[li])           # (H, S, S)
        Hh, Sq, _Sk = attn.shape
        q, k = qk[li] if qk[li] is not None else (None, None)
        ctx = _build_ctx(Sq, Hh, proxy_hd, attn, q, k,
                         budget, li, n_layers, sink_tokens, observation_window)
        sel = meth.select_keep_mask(ctx)

        # method's per-head alignment: for each head, take its own top-`budget`
        # keys (by the attention that head itself receives) and count how many of
        # them fall inside the method's global keep set. High = this head's
        # attention is well covered by the method's retained cache. This is a true
        # per-head signal (P.sum(-1) -> (H,S)) and differs from the ~uniform
        # aggregate, so it ranks depths by how much of their heads' cache the
        # method retains.
        P = attn / attn.sum(-1, keepdims=True).clip(1e-12)   # (H,S,S) rows sum 1 over keys
        # per (head, query) stats, then averaged over queries -> per-head scalar
        ent = -(P * np.log(P.clip(1e-12))).sum(-1)   # (H,S) entropy per head,query
        ent_h = ent.mean(axis=1)                     # (H,)
        focus_ent = 1.0 - ent_h / logN               # 1=peaky, 0=uniform
        top1 = P.max(-1)                             # (H,S) single-key mass
        top1_h = top1.mean(axis=1)                   # (H,)
        top1_h = (top1_h - 1.0 / N) / max(1e-9, (1.0 - 1.0 / N))  # -> [0,1]
        focus = 0.5 * focus_ent + 0.5 * top1_h       # (H,) per-head focus

        keep_mask = np.asarray(sel.keep_mask, dtype=bool)
        if keep_mask.shape[0] > Sq:
            keep_mask = keep_mask[:Sq]
        elif keep_mask.shape[0] < Sq:
            keep_mask = np.pad(keep_mask, (0, Sq - keep_mask.shape[0]), constant_values=False)
        recv = P.sum(-1)                             # (H,S) per-head received
        per_head_kept = []
        for h in range(min(Hh, 32)):
            hr = recv[h]
            topk = set(np.argsort(-hr)[:budget].tolist())
            per_head_kept.append(int(sum(1 for t in topk if keep_mask[t])))
        method_keep = float(np.mean(per_head_kept)) if per_head_kept else 0.0

        layers_out.append({
            "layer": li, "heads": int(Hh),
            "focus_mean": round(float(focus.mean()), 4),
            "focus_median": round(float(np.median(focus)), 4),
            "focus_spread": round(float(focus.std()), 4),
            "method_keep": round(method_keep, 2),
            "heads_focus": [round(float(x), 4) for x in focus[:16]],
            "heads_keep": per_head_kept[:16],
        })

    mx = max((l["focus_mean"] for l in layers_out), default=0.0)
    mn = min((l["focus_mean"] for l in layers_out), default=0.0)
    frng = (mx - mn) or 1.0
    kmax = max((l["method_keep"] for l in layers_out), default=1.0) or 1.0
    kmin = min((l["method_keep"] for l in layers_out), default=0.0)
    krng = (kmax - kmin) or 1.0
    for l in layers_out:
        f_n = (l["focus_mean"] - mn) / frng
        k_n = (l["method_keep"] - kmin) / krng
        l["focus_norm"] = round(f_n, 4)
        l["keep_norm"] = round(k_n, 4)
        # combined aggregate head importance: how strong this layer's heads are
        # (focus) *and* how much of their cache the selected method retains.
        # Weighting focus slightly higher keeps it a true "head importance" map
        # while the keep term makes the ranking shift with the method.
        l["imp_score"] = round(0.6 * f_n + 0.4 * k_n, 4)
    ranked = sorted(range(n_layers), key=lambda i: -layers_out[i]["imp_score"])
    return {
        "method": method, "kq_source": kq_source,
        "n_layers": n_layers, "frac": frac, "budget": budget,
        "focus_max": round(mx, 4), "focus_min": round(mn, 4),
        "keep_max": round(kmax, 2), "keep_min": round(kmin, 2),
        "layers": layers_out, "ranked": ranked,
    }


# --------------------------------------------------------------------------- public API
@torch.no_grad()
def score_kv_methods(model, ids, y, m, m_eff, names: List[str], N: int, frac: float,
                     sink_tokens: int = SINK, observation_window: int = 32,
                     max_layers: Optional[int] = None,
                     overrides: Optional[dict] = None,
                     export_layer_masks: bool = False):
    """Run each named kv method per-layer on REAL attention + real Q/K, aggregate
    the per-layer keep masks to a global union keep set, and measure TRUE dNLL.

    ``overrides``: optional {method_name: {"frac": f, "sink": int, "window": int}}
    -- per-method config so each method (or a whole category) can be tuned
    independently.  Only these three knobs are real: they are the only ctx fields
    the 21 methods consume (see kv_methods/*).
    """
    from .kv_methods import get_method, available_methods
    overrides = overrides or {}

    names = list(dict.fromkeys(names))           # de-dup, keep order
    unknown = [n for n in names if n not in available_methods()]
    if unknown:
        raise ValueError(f"Unknown kv method(s): {unknown}. Available: {available_methods()}")

    dev = ids.device
    attentions, qk, kq_source = capture_model_state(model, ids)
    proxy_hd = _head_dim_of(model)
    n_layers = len(attentions)
    if max_layers:
        n_layers = min(n_layers, int(max_layers))
    budget = k_budget(N, frac)

    # nll_ref measured once (full cache)
    nll_ref, _ = nll_for_policy(model, ids, y, np.arange(N), m, m_eff)

    # tie-break score: how much attention each token *received* (model's own
    # measurement) -- used to order equal multi-layer vote counts deterministically.
    attn_receive = np.zeros(N, dtype=np.float64)
    for li in range(n_layers):
        attn_receive += _attn_to_numpy(attentions[li]).sum(axis=(0, 1))

    rows = []
    for name in names:
        meth = get_method(name)
        ov = overrides.get(name, {}) or {}
        frac_m = max(0.02, min(0.98, float(ov.get("frac", frac))))
        budget_m = k_budget(N, frac_m)
        sink_m = max(0, int(ov.get("sink", sink_tokens)))
        window_m = max(1, int(ov.get("window", observation_window)))
        per_layer_kept = []
        per_layer_masks: List[np.ndarray] = []   # only filled when export_layer_masks
        per_layer_heads: List[np.ndarray] = []   # per-head masks (H,N) where available
        votes = np.zeros(N, dtype=np.float64)   # how many layers wanted each token
        score_sum = np.zeros(N, dtype=np.float64)   # summed per-token importance
        score_cnt = 0                             # how many layers supplied scores
        layer_warn = None
        wants_draft = name == "specattn"     # cross-layer draft-alternative signal
        for li in range(n_layers):
            attn = _attn_to_numpy(attentions[li])
            q, k = qk[li] if qk[li] is not None else (None, None)
            aux = None
            if wants_draft:
                # SpecAttn's draft-model surrogate: a shallower layer's attention
                # (the paper maps draft->verifier layers by KL similarity).
                aux = {"attn_draft": _attn_to_numpy(attentions[max(0, li // 2)])}
            ctx = _build_ctx(N, attn.shape[0], proxy_hd, attn, q, k,
                             budget_m, li, n_layers, sink_m, window_m, aux=aux)
            sel = meth.select_keep_mask(ctx)
            mask = np.asarray(sel.keep_mask, dtype=bool)
            if mask.shape[0] > N:
                mask = mask[:N]
            k_li = int(mask.sum())
            per_layer_kept.append(k_li)
            if export_layer_masks:
                if mask.shape[0] < N:
                    mask = np.pad(mask, (0, N - mask.shape[0]), constant_values=False)
                per_layer_masks.append(mask[:N])
                ph = getattr(sel, "per_head_keep_mask", None)
                if ph is not None:
                    ph = np.asarray(ph, dtype=bool)
                    if ph.shape[-1] < N:
                        ph = np.pad(ph, ((0, 0), (0, N - ph.shape[-1])), constant_values=False)
                    per_layer_heads.append(ph[:, :N])
            # Budget-weighted vote: with UNIFORM per-layer budgets k_li is a
            # constant and this equals the plain vote count, but it lets
            # per-layer-schedule methods (PyramidKV/AdaKV) differ from the
            # flat-budget method they share scoring with — lower layers that
            # keep more tokens vote (and score) proportionally stronger.
            votes += mask.astype(np.float64) * float(k_li)
            if sel.scores is not None:
                s = np.asarray(sel.scores, dtype=np.float64).ravel()
                if s.shape[0] > N:
                    s = s[:N]
                elif s.shape[0] < N:
                    s = np.pad(s, (0, N - s.shape[0]))
                # NOTE: deliberately NO per-layer renormalization here — with a
                # constant k_li the weighted mean below reduces exactly to the
                # previous plain mean, so uniform-budget methods reproduce the
                # committed matrix numbers bit-for-bit.
                score_sum += np.where(np.isfinite(s), s, 0.0) * float(k_li)
                score_cnt += k_li
            if sel.info.get("warning"):
                layer_warn = sel.info["warning"]

        # Keep-all references (e.g. full_kv) keep the whole cache at EVERY layer
        # -> their natural global keep set is all N tokens (dNLL ~= 0).  Forcing
        # them to `budget` would corrupt the reference row.
        keep_all = min(per_layer_kept) >= N
        if keep_all:
            keep = np.arange(N)
            agg = "keep-all reference (full cache)"
        else:
            # Eviction methods: global keep set = multi-layer consensus at the
            # SAME budget the method was asked to keep per-layer: attention-sink
            # positions (never evicted) plus the top (budget - sink) tokens
            # ranked by (#layers that kept it), ties broken by real attention
            # received. A fair same-compression-rate comparison, unlike a naive
            # union (which would keep far more than `budget` and flatter every
            # method).
            sink_keep = np.arange(0, min(sink_m, N))
            rest = np.arange(N)
            rest = rest[~np.isin(rest, sink_keep)]
            order = np.lexsort((rest, -attn_receive[rest], -votes[rest]))
            n_rest = max(budget_m - len(sink_keep), 0)
            keep = np.sort(np.concatenate([sink_keep, rest[order[:n_rest]]]))
            agg = "per-layer real attn+Q/K; global=multi-layer consensus @budget"
        nll_p, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
        note = agg
        if kq_source != "real":
            note += "; kq=proxy"
        if layer_warn:
            note += f"; {layer_warn}"

        # Per-token importance for this method: the mean (across layers) of the
        # method's OWN scores, min-max normalized to [0,1] so the UI can compare
        # methods on the same scale.  Methods that don't expose scores (the two
        # unverified stubs) fall back to the multi-layer keep-vote count.
        if score_cnt > 0:
            imp_raw = score_sum / score_cnt
        else:
            imp_raw = votes
        imp_norm = _minmax(imp_raw)
        rows.append({
            "method": name, "nll": round(float(nll_p), 6),
            "delta_nll": round(float(nll_p - nll_ref), 6),
            "frac_used": round(frac_m, 3), "budget_used": int(budget_m),
            "sink_used": int(sink_m), "window_used": int(window_m),
            "kept_fraction": round(float(len(keep)) / N, 3),
            "has_scores": bool(score_cnt > 0),
            "imp": [round(float(x), 4) for x in imp_norm],
            "kept": [bool(b) for b in keep_mask_arr(N, keep)],
            "per_layer_kept": per_layer_kept,
            "note": note,
        })
        if export_layer_masks:
            rows[-1]["layer_masks"] = [m.tolist() for m in per_layer_masks]
            if len(per_layer_heads) == n_layers:
                rows[-1]["layer_head_masks"] = [m.tolist() for m in per_layer_heads]
    return {"nll_ref": round(float(nll_ref), 6), "kq_source": kq_source,
            "n_layers": n_layers, "budget": budget, "methods": rows,
            "attn_receive_norm": [round(float(x), 4) for x in _minmax(attn_receive)]}


def all_method_names() -> List[str]:
    from .kv_methods import available_methods
    return available_methods()