"""Real Future-KL oracle engine.

CANONICAL Idea-6 definition (authoritative):

    P = [t_0 .. t_{N-1}]                    prompt tokens
    Y = [y_0 .. y_{m-1}]                    fixed greedy continuation of the full prompt
    S      = P || Y           ->  p_k     = p(. | P, Y_<k)         for k = 0..m-1
    S^(-i) = P \\ {t_i} || Y   ->  q_{i,k} = p(. | P^(-i), Y_<k)

    D[i, k]  = KL( p_k || q_{i,k} )        (full-vocab, real logits)
    imp(t_i) = SUM_k D[i, k]               (= D.sum(axis=1))

So the unit of measurement is always ONE TOKEN: every prompt token gets its own
leave-one-out forward; tokens are NEVER merged into multi-token blocks.
The canonical intervention is ``remove`` = physical deletion of t_i from the prompt
with the same fixed Y appended; every remaining token keeps its ORIGINAL RoPE
position id (explicit position policy of the protocol - no reindexing).

Other interventions are kept only as ablation variants:

  * evict - mask-only eviction (removed unit's positions zeroed in the attention
            mask, sequence/cache untouched) - matches KV-cache masking semantics;
  * zero  - token and position kept, input embeddings zeroed.

Reference predictive distribution is generated greedily on the full prompt; every
intervention is scored by the *actual* KL between the reference and the intervened
model's per-future-step logits.  No synthetic constants anywhere.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from . import config

# Number of leading prompt tokens never eligible as "important".
SINK: int = 4


# --------------------------------------------------------------------------- HF plumbing
def config_max_len(cfg, fallback: int = 8192) -> int:
    candidates = [cfg]
    if hasattr(cfg, "text_config"):
        candidates.append(cfg.text_config)
    for c in candidates:
        for key in ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length"):
            if hasattr(c, key) and getattr(c, key):
                return int(getattr(c, key))
    return fallback


def kv_to_legacy(pkv):
    if hasattr(pkv, "to_legacy_cache"):
        try:
            return pkv.to_legacy_cache()
        except Exception:
            pass
    if hasattr(pkv, "layers"):
        tuple_per_layer = []
        for l in pkv.layers:
            if hasattr(l, "keys") and hasattr(l, "values"):
                tuple_per_layer.append((l.keys, l.values))
            elif hasattr(l, "key_cache") and hasattr(l, "value_cache"):
                tuple_per_layer.append((l.key_cache, l.value_cache))
            elif hasattr(l, "keys_and_values"):
                k, v = zip(*l.keys_and_values)
                tuple_per_layer.append((torch.cat(list(k), 2), torch.cat(list(v), 2)))
            else:
                raise AttributeError(f"cache layer {type(l).__name__}: unknown KV fields")
        return tuple(tuple_per_layer)
    return tuple(pkv)


def legacy_to_cache(legacy):
    from transformers import DynamicCache
    cache = DynamicCache()
    for k, v in legacy:
        cache.update(k, v, 0)
    return cache


def k_budget(n: int, frac: float) -> int:
    return max(1, int(round(frac * n)))


def truncate_ids(ids: torch.Tensor, max_tokens: int, side: str = "right") -> torch.Tensor:
    """[v2] Cut an over-long prompt to ``max_tokens``.

    side="right": keep the FIRST tokens (original behaviour; drops the end of the prompt,
                  i.e. the question and the chat generation prompt);
    side="left" : keep the LAST tokens (the end of the prompt is preserved).
    """
    if ids.shape[1] <= max_tokens:
        return ids
    if side == "left":
        return ids[:, -max_tokens:]
    if side == "right":
        return ids[:, :max_tokens]
    raise ValueError(f"truncate side must be 'left' or 'right', got {side!r}")


def topk_indices(scores: np.ndarray, k: int, allowed: np.ndarray) -> np.ndarray:
    """Top-k argmax of ``scores`` restricted to ``allowed`` (index array), else -inf.

    (Port of the validated common.topk_indices: the third argument is an index array of
    *allowed* positions, not a boolean mask.)"""
    allowed = np.asarray(allowed, dtype=np.int64)
    n = int(scores.shape[0])
    full = np.full((n,), -np.inf, dtype=np.float64)
    a = allowed[(allowed >= 0) & (allowed < n)]
    full[a] = scores[a]
    k = min(int(k), a.size)
    if k <= 0:
        return np.array([], dtype=np.int64)
    return np.argpartition(full, -k)[-k:]


def make_units(N: int, max_units: int = 0) -> Tuple[int, List[Tuple[int, int]]]:
    """Canonical Idea-6 units: ONE UNIT PER TOKEN - always.

    imp(t_i) is defined as SUM_k KL(p_k || q_{i,k}) where P^(-i) removes exactly one
    token t_i.  Merging tokens into multi-token blocks would measure a different
    quantity, so ``max_units`` is accepted only for backward compatibility and ignored.
    Cost is handled by batching (see run_remove), never by coarsening the units.
    """
    return 1, [(i, i + 1) for i in range(N)]


def select_important(imp_tok: np.ndarray, units: List[Tuple[int, int]], N: int, frac: float,
                     sink: int) -> np.ndarray:
    K = min(k_budget(N, frac), max(N - sink, 1))
    if all(e - s == 1 for s, e in units):
        return np.sort(topk_indices(imp_tok, K, np.arange(sink, N)))
    order = sorted(range(len(units)), key=lambda u: -imp_tok[units[u][0]])
    picked: List[int] = []
    for u in order:
        s, e = units[u]
        if len(picked) >= K:
            break
        picked.extend(range(s, e))
    return np.sort(np.asarray(picked, dtype=np.int64))


def evidence_token_idx(text: str, offsets: List[Tuple[int, int]], evidence: Optional[List[str]]) -> List[int]:
    idx: set = set()
    for e in evidence or []:
        s = text.find(e)
        if s < 0:
            continue
        t = s + len(e)
        for j, (a, b) in enumerate(offsets):
            if b > a and b > s and a < t:
                idx.add(j)
    return sorted(idx)


# --------------------------------------------------------------------------- forward path
@torch.no_grad()
def fwd(model, keep: Optional[int] = None, **kw):
    # ----- packed-sequence guard (review round-11) ------------------------------------------
    # transformers >= ~4.5x (verified active on our own 5.20.2, tools/packed_gap_test.py:
    # max |gap - guarded| = 17.8 on gemma-3-4b-pt) reads ANY jump in position_ids as the
    # start of a new packed sequence when no attention_mask is given and no cache is
    # present (masking_utils.find_packed_sequence_indices): tokens after the jump can then
    # no longer attend to tokens before it and the context is silently cut in two.
    # run_remove keeps the ORIGINAL positions, so removing one token creates exactly such
    # a jump.  An explicit all-ones attention_mask switches the inference off.  For
    # contiguous positions the ones-mask is a no-op, so every other scheme is unaffected.
    if kw.get("position_ids") is not None and kw.get("attention_mask") is None:
        ref = kw.get("input_ids") if kw.get("input_ids") is not None else kw.get("inputs_embeds")
        if ref is not None:
            kw["attention_mask"] = torch.ones(ref.shape[:2], dtype=torch.long, device=ref.device)
    if keep is not None:
        try:
            out = model(logits_to_keep=keep, **kw)
            out.logits = out.logits[:, -keep:]
            return out
        except TypeError:
            pass
    out = model(**kw)
    if keep is not None:
        out.logits = out.logits[:, -keep:]
    return out


@torch.no_grad()
def generate_ref(model, tok, ids, m: int) -> Tuple[torch.Tensor, int]:
    """Greedily generate the fixed future continuation Y; return (y padded to m, m_eff)."""
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=m, do_sample=False,
                         num_beams=1, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    y = out[:, ids.shape[1]:]
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    m_eff = y.shape[1]
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            m_eff = j + 1
            break
    if y.shape[1] < m:
        y = torch.cat([y, torch.full((1, m - y.shape[1]), tok.eos_token_id, device=y.device, dtype=y.dtype)], 1)
    return y, m_eff


def kl_rows(p_ref, lp) -> torch.Tensor:
    if hasattr(lp, "shape") and lp.dim() == 2:
        lp = lp[None]
    lp_ref = torch.log(p_ref.clamp_min(1e-30))
    return (p_ref[None] * (lp_ref[None] - lp)).sum(-1)


def divergence_rows(p_ref, lp, metric: str = "kl") -> torch.Tensor:
    """Row-wise divergence between reference probabilities and perturbed log-probs.

    metric: 'kl' -> KL(ref||pert); 'reverse_kl' -> KL(pert||ref); 'jsd' -> symmetric
    Jansen-Shannon (computed on the averaged mixture). All in fp32, real values.
    """
    if hasattr(lp, "shape") and lp.dim() == 2:
        lp = lp[None]
    lp_ref = torch.log(p_ref.clamp_min(1e-30))
    lp_p = lp.float()
    if metric == "kl":
        return (p_ref[None] * (lp_ref[None] - lp_p)).sum(-1)
    if metric == "reverse_kl":
        p_p = lp_p.exp().clamp_min(1e-30)
        return (p_p[None] * (lp_p[None] - lp_ref[None])).sum(-1)
    if metric == "jsd":
        p_p = lp_p.exp().clamp_min(1e-30)
        m = 0.5 * (p_ref[None] + p_p)
        lm = torch.log(m.clamp_min(1e-30))
        return 0.5 * ((p_ref[None] * (lp_ref[None] - lm)).sum(-1)
                      + (p_p * (lp_p[None] - lm)).sum(-1))
    raise ValueError(metric)


def groups_by_len(units: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    g: Dict[int, List[int]] = {}
    for u, (s, e) in enumerate(units):
        g.setdefault(e - s, []).append(u)
    return g


# --------------------------------------------------------------------------- schemes
@torch.no_grad()
def run_evict(model, ids, y, units, m, m_eff, batch_tokens, max_batch, metric: str = "kl"):
    """Compute the Idea6 diffs matrix with the ``evict`` scheme.

    Mask-only eviction on a full (re)forward: the removed unit's positions are zeroed in the
    attention mask while every token keeps its ORIGINAL position id (true eviction, not
    compaction).  Same semantics as the cached prefill version, but cache-independent so it is
    correct for sliding-window / hybrid-cache models (gemma-3) too.

    Protocol (matches the validated oracle):
        * reference p_ref = full forward over P||Y (nothing evicted), rows predicting y_0..y_{m-1};
        * diffs[:, 0] stays 0 (prefill row untouched by eviction);
        * steps beyond m_eff are zeroed (after the reference EOS).
    """
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])      # generation may stop at EOS before m tokens
    m_eff = min(m_eff, m)
    S = torch.cat([ids, y], 1)                                  # [1, N+m]
    all_pos = torch.arange(N + m, device=dev)[None]             # [1, N+m]
    U = len(units)
    B = max(1, min(max_batch, batch_tokens // max(N + m, 1)))

    def fwd_masked(mask):
        return tobatch(fwd(model, keep=m + 1, input_ids=S.expand(mask.shape[0], -1),
                           position_ids=all_pos.expand(mask.shape[0], -1),
                           attention_mask=mask, **config.USE_CACHE_KW).logits[:, :m])

    def tobatch(rows):                                          # rows [B', m, V] (keep=m+1, sliced)
        return torch.log_softmax(rows.float(), -1)

    # reference: full (nothing evicted)
    ones = torch.ones(1, N + m, dtype=torch.long, device=dev)
    p_ref = fwd_masked(ones)[0].exp()                           # [m, V]
    diffs = np.zeros((U, m), dtype=np.float32)
    fw = 1
    for b0 in range(0, U, B):
        chunk = units[b0:b0 + B]
        Bc = len(chunk)
        mask = torch.ones(Bc, N + m, dtype=torch.long, device=dev)
        for j, (s, e) in enumerate(chunk):
            mask[j, s:e] = 0
        lp = fwd_masked(mask)                                   # [Bc, m, V]
        d = divergence_rows(p_ref, lp, metric).cpu().numpy()
        diffs[b0:b0 + Bc] = d
        fw += 1
    diffs[:, 0] = 0.0                                           # prefill row untouched by eviction
    diffs[:, m_eff:] = 0.0
    return diffs, fw


@torch.no_grad()
def run_zero(model, ids, y, units, m, m_eff, batch_tokens, max_batch, metric: str = "kl"):
    """``zero`` scheme: keep every token AND its original position, but zero-out the input
    embeddings of the removed unit's positions (a genuinely different intervention from
    eviction's attention-masking). Reference protocol identical to the other schemes."""
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])      # generation may stop at EOS before m tokens
    m_eff = min(m_eff, m)
    S = torch.cat([ids, y], 1)
    pos_all = torch.arange(N + m, device=dev)[None]
    emb = model.get_input_embeddings()(S)                       # [1, L, D]
    U = len(units)
    B = max(1, min(max_batch, batch_tokens // max(N + m, 1)))

    def fwd_emb(emb_t):
        out = fwd(model, keep=m + 1, inputs_embeds=emb_t,
                  position_ids=pos_all.expand(emb_t.shape[0], -1), **config.USE_CACHE_KW)
        return torch.log_softmax(out.logits[:, :m].float(), -1)

    p_ref = fwd_emb(emb)[0].exp()
    diffs = np.zeros((U, m), dtype=np.float32)
    fw = 1
    for b0 in range(0, U, B):
        chunk = units[b0:b0 + B]
        Bc = len(chunk)
        eb = emb.expand(Bc, -1, -1).clone()
        for j, (s, e) in enumerate(chunk):
            eb[j, s:e] = 0
        lp = fwd_emb(eb)
        diffs[b0:b0 + Bc] = divergence_rows(p_ref, lp, metric).cpu().numpy()
        fw += 1
    diffs[:, 0] = 0.0
    diffs[:, m_eff:] = 0.0
    return diffs, fw


@torch.no_grad()
def run_neutral(model, ids, y, units, m, m_eff, batch_tokens, max_batch, metric: str = "kl"):
    """``neutral`` scheme (review round-6, section 2.2): like ``zero`` in keeping every token
    AND its original position, but the target positions get the MEAN input-embedding vector of
    the whole vocabulary instead of the zero vector.  The zero vector sits far outside the
    embedding distribution; the mean vector is a single in-distribution point that carries no
    token-specific content.  Comparing remove/zero/neutral separates "downstream vectors
    changed" (all three move it) from "off-manifold shock" (zero only).
    Reference protocol identical to the other schemes."""
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])
    m_eff = min(m_eff, m)
    S = torch.cat([ids, y], 1)
    pos_all = torch.arange(N + m, device=dev)[None]
    emb = model.get_input_embeddings()(S)                       # [1, L, D]
    W = model.get_input_embeddings().weight
    mu = W.float().mean(0).to(emb.dtype).to(dev)                # [D] vocabulary-mean vector
    U = len(units)
    B = max(1, min(max_batch, batch_tokens // max(N + m, 1)))

    def fwd_emb(emb_t):
        out = fwd(model, keep=m + 1, inputs_embeds=emb_t,
                  position_ids=pos_all.expand(emb_t.shape[0], -1), **config.USE_CACHE_KW)
        return torch.log_softmax(out.logits[:, :m].float(), -1)

    p_ref = fwd_emb(emb)[0].exp()
    diffs = np.zeros((U, m), dtype=np.float32)
    fw = 1
    for b0 in range(0, U, B):
        chunk = units[b0:b0 + B]
        Bc = len(chunk)
        eb = emb.expand(Bc, -1, -1).clone()
        for j, (s, e) in enumerate(chunk):
            eb[j, s:e] = mu
        lp = fwd_emb(eb)
        diffs[b0:b0 + Bc] = divergence_rows(p_ref, lp, metric).cpu().numpy()
        fw += 1
    diffs[:, 0] = 0.0
    diffs[:, m_eff:] = 0.0
    return diffs, fw


@torch.no_grad()
def run_remove(model, ids, y, units, m, m_eff, batch_tokens, max_batch, metric: str = "kl"):
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])      # generation may stop at EOS before m tokens
    m_eff = min(m_eff, m)
    S = torch.cat([ids, y], 1)
    pos_all = torch.arange(N + m, device=dev)

    def rows(seq, pos):
        out = fwd(model, keep=m + 1, input_ids=seq, position_ids=pos, **config.USE_CACHE_KW)
        return torch.log_softmax(out.logits[:, :m].float(), -1)

    p_ref = rows(S, pos_all[None])[0].exp()
    diffs = np.zeros((len(units), m), dtype=np.float32)
    fw = 1
    for ln, us in groups_by_len(units).items():
        B = max(1, min(max_batch, batch_tokens // max(N + m, 1)))
        for b in range(0, len(us), B):
            chunk = us[b:b + B]
            seqs = torch.stack([torch.cat([S[0, :units[u][0]], S[0, units[u][1]:]]) for u in chunk])
            poss = torch.stack([torch.cat([pos_all[:units[u][0]], pos_all[units[u][1]:]]) for u in chunk])
            diffs[chunk] = divergence_rows(p_ref, rows(seqs, poss), metric).cpu().numpy()
            fw += 1
    diffs[:, m_eff:] = 0.0
    return diffs, fw



@torch.no_grad()
def run_swap(model, ids, y, units, m, m_eff, batch_tokens, max_batch, metric: str = "kl",
             repl_ids=None):
    """[v2] Position-control intervention used by experiment X2.

    Every unit is REPLACED (same length, same position ids) by a replacement token drawn
    from ``repl_ids`` instead of being deleted.  The divergence is averaged over the
    replacement tokens, giving s_i = "how much does ANY perturbation at position i move the
    continuation".  If imp_remove(i) is almost fully explained by s_i and by the position
    itself, the oracle mostly measures locality/sensitivity of the position, not the
    content of the token.

    A replacement that equals the original token would be a no-op; for such pairs the next
    candidate (cyclically) is used.  Reference protocol identical to ``run_remove``.
    """
    if repl_ids is None or len(repl_ids) == 0:
        raise ValueError("run_swap needs at least one replacement token id")
    N = ids.shape[1]
    dev = ids.device
    m = min(m, y.shape[1])
    m_eff = min(m_eff, m)
    S = torch.cat([ids, y], 1)
    pos_all = torch.arange(N + m, device=dev)[None]
    R = [int(t) for t in repl_ids]

    def rows(seq):
        out = fwd(model, keep=m + 1, input_ids=seq,
                  position_ids=pos_all.expand(seq.shape[0], -1), **config.USE_CACHE_KW)
        return torch.log_softmax(out.logits[:, :m].float(), -1)

    p_ref = rows(S)[0].exp()
    U = len(units)
    diffs = np.zeros((U, m), dtype=np.float64)
    fw = 1
    B = max(1, min(max_batch, batch_tokens // max(N + m, 1)))
    orig = S[0].tolist()
    for r in range(len(R)):
        for b0 in range(0, U, B):
            chunk = units[b0:b0 + B]
            seqs = S.expand(len(chunk), -1).clone()
            for j, (s_, e_) in enumerate(chunk):
                cand = next((R[(r + q) % len(R)] for q in range(len(R))
                             if any(orig[t] != R[(r + q) % len(R)] for t in range(s_, e_))), R[r])
                seqs[j, s_:e_] = cand
            diffs[b0:b0 + len(chunk)] += divergence_rows(p_ref, rows(seqs), metric).cpu().numpy() / len(R)
            fw += 1
    diffs[:, m_eff:] = 0.0
    return diffs.astype(np.float32), fw


# --------------------------------------------------------------------------- attention importances (H2O-style, REAL)
@torch.no_grad()
def attention_receive(model, ids) -> np.ndarray:
    """Sum of attention received by each prompt token, across heads/layers (H2O recency-attn baseline)."""
    dev = ids.device
    out = fwd(model, use_cache=False, output_attentions=True, input_ids=ids)
    attns = out.attentions  # tuple over layers
    total = torch.zeros(ids.shape[1], device=dev)
    for la in attns:
        # la: [B, H, T, T]
        a = la[0].float()
        total = total + a.sum(0)              # sum over heads
    imp = total.cpu().numpy()
    imp /= (imp.max() + 1e-12)
    return imp


# --------------------------------------------------------------------------- tokenizer/offsets helpers
def token_offsets(tokencodes, text):
    """Approximate per-token character offsets via straight concat search (fast, good enough for
    evidence highlighting and for rendering)."""
    # Use encoding.offsets when the tokenizer exposes ``return_offsets_mapping``.
    offs = getattr(tokencodes, "offsets", None)
    if offs is not None:
        return [tuple(o) for o in offs]
    # fallback: reconstruct by scanning
    result = []
    pos = 0
    for t in tokencodes.tokens[1:]:
        s = text.find(t, pos)
        if s < 0:
            s, e = pos, pos + len(t)
        else:
            e = s + len(t)
        result.append((s, e))
        pos = max(pos, e)
    return result
