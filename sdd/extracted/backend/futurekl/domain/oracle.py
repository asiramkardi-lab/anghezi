"""Future-KL oracle: leave-one-out causal token importance.

imp(t_i) = sum_{k<m_eff} KL( p_full(.|P, y_<k) || p_without_i(.|P\\t_i, y_<k) )
(direction configurable, see OracleConfig.kl_direction).

Article I: pure torch. Article V: everything under inference_mode, bf16 model / float64 scores.
Efficiency: removing ONE token gives equal-length inputs => batching needs no padding; only the
last m positions' logits are materialised (logits_to_keep) because vocab can be ~262k.
"""
from __future__ import annotations
import copy
import inspect
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Sequence

import torch

from .errors import Cancelled

Semantics = Literal["remove", "mask", "zero"]
KLDirection = Literal["full_to_removed", "removed_to_full"]


@dataclass(frozen=True)
class OracleConfig:
    semantics: Semantics = "remove"
    sink: int = 4
    batch_size: int = 8
    kl_direction: KLDirection = "full_to_removed"
    min_m_eff: int = 4


@dataclass
class OracleResult:
    importance: torch.Tensor   # (N,) float64, NaN at sink positions
    per_step: torch.Tensor     # (N, m_eff) float32, NaN at sink positions
    m_eff: int
    n_tokens: int
    final_batch_size: int


def _tail_kw(model, m: int) -> dict:
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return {name: m}
    return {}


def _tail_logits(model, m: int, **kw) -> torch.Tensor:
    # NOTE: never pass use_cache here. In transformers>=5 the explicit use_cache=False selects a
    # different attention kernel than the model default and silently changes logits (~1e-2).
    out = model(**_tail_kw(model, m), **kw)
    return out.logits[:, -m:, :]


def _logprobs(logits: torch.Tensor) -> torch.Tensor:
    # float64: see _kl_rows — cancellation-sensitivity requires double log-probs (Article V).
    return torch.log_softmax(logits.double(), dim=-1)


def _base_logprobs(model, P: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    ids = torch.cat([P, Y[:-1]])
    pos = torch.arange(ids.numel(), device=P.device)
    lg = _tail_logits(model, Y.numel(), input_ids=ids[None], position_ids=pos[None])
    return _logprobs(lg[0])  # (m, V)


def _prefill_cache(model, P: torch.Tensor):
    pos = torch.arange(P.numel() - 1, device=P.device)[None]
    return model(input_ids=P[:-1][None], position_ids=pos, use_cache=True).past_key_values


def _chunk_logprobs(model, P, Y, sets: Sequence[Sequence[int]], semantics: Semantics, cache=None):
    """Log-probs (B, m, V) of y-steps when each row intervenes on its own index set.
    All sets in one call must have equal size (true for single-token chunks)."""
    dev = P.device
    B, m = len(sets), Y.numel()
    size = len(sets[0])
    assert all(len(s) == size for s in sets), "sets must have equal size"
    base_ids = torch.cat([P, Y[:-1]])
    L = base_ids.numel()
    rows = torch.arange(B, device=dev)
    if semantics == "remove":
        keep = torch.ones(B, L, dtype=torch.bool, device=dev)
        for b, s in enumerate(sets):
            if size:
                keep[b, list(s)] = False
        ids = base_ids.expand(B, L)[keep].view(B, L - size)
        pos = torch.arange(L, device=dev).expand(B, L)[keep].view(B, L - size)  # original positions kept
        lg = _tail_logits(model, m, input_ids=ids, position_ids=pos)
    elif semantics == "zero":
        emb = model.get_input_embeddings()(base_ids).unsqueeze(0).repeat(B, 1, 1)
        for b, s in enumerate(sets):
            if size:
                emb[b, list(s)] = 0
        pos = torch.arange(L, device=dev).expand(B, L)
        lg = _tail_logits(model, m, inputs_embeds=emb, position_ids=pos)
    elif semantics == "mask":
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(B)
        attn = torch.ones(B, L, dtype=torch.long, device=dev)
        for b, s in enumerate(sets):
            if size:
                attn[b, list(s)] = 0
        dec = torch.cat([P[-1:], Y[:-1]]).expand(B, m)
        pos = torch.arange(L - m, L, device=dev).expand(B, m)
        out = model(input_ids=dec, attention_mask=attn, position_ids=pos, past_key_values=c, use_cache=True)
        lg = out.logits[:, -m:, :]
    else:
        raise ValueError(f"unknown semantics: {semantics}")
    return _logprobs(lg)


def _kl_rows(base_lp: torch.Tensor, lp: torch.Tensor, direction: KLDirection) -> torch.Tensor:
    # KL per step MUST be accumulated in float64: KL values can be ~1e-5 while logits are O(10),
    # so float32 catastrophic cancellation destroys the result (SC-001 tolerance). Loop per step
    # to avoid materialising a (B, m, V) float64 copy of the log-probs (V can be ~262k).
    outs = []
    for k in range(lp.shape[1]):
        b_lp = base_lp[k].double()           # (V,)
        q_lp = lp[:, k].double()             # (B, V)
        if direction == "full_to_removed":
            outs.append((b_lp.exp() * (b_lp - q_lp)).sum(-1))
        else:
            q = q_lp.exp()
            outs.append((q * (q_lp - b_lp)).sum(-1))
    return torch.stack(outs, dim=1).clamp_min_(0)  # (B, m)


@torch.inference_mode()
def compute_importance(
    model, prompt_ids: torch.Tensor, cont_ids: torch.Tensor, cfg: OracleConfig = OracleConfig(),
    *, on_progress: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> OracleResult:
    dev = next(model.parameters()).device
    P = prompt_ids.to(dev).long().flatten()
    Y = cont_ids.to(dev).long().flatten()
    N, m = P.numel(), Y.numel()
    if N <= cfg.sink:
        raise ValueError(f"prompt has {N} tokens; need more than sink={cfg.sink}")
    if m < cfg.min_m_eff:
        raise ValueError(f"m_eff={m} < min_m_eff={cfg.min_m_eff}")
    base_lp = _base_logprobs(model, P, Y)
    cache = _prefill_cache(model, P) if cfg.semantics == "mask" else None
    cand = list(range(cfg.sink, N))
    imp = torch.full((N,), float("nan"), dtype=torch.float64)
    per = torch.full((N, m), float("nan"), dtype=torch.float32)
    bs, done = max(1, cfg.batch_size), 0
    while done < len(cand):
        if should_cancel and should_cancel():
            raise Cancelled()
        chunk = cand[done: done + bs]
        try:
            lp = _chunk_logprobs(model, P, Y, [[i] for i in chunk], cfg.semantics, cache)
            kl = _kl_rows(base_lp, lp, cfg.kl_direction)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            continue
        rows = torch.as_tensor(chunk)
        per[rows] = kl.float().cpu()
        imp[rows] = kl.double().sum(-1).cpu()
        done += len(chunk)
        if on_progress:
            on_progress(done, len(cand))
    return OracleResult(imp, per, m, N, bs)


@torch.inference_mode()
def mean_nll(model, prompt_ids, cont_ids, idxs: Sequence[int], semantics: Semantics = "remove") -> float:
    """Mean per-token NLL of Y after intervening on idxs (empty => baseline)."""
    dev = next(model.parameters()).device
    P = prompt_ids.to(dev).long().flatten()
    Y = cont_ids.to(dev).long().flatten()
    idxs = list(idxs)
    sem = semantics if idxs else "remove"       # baseline never needs a cache
    cache = _prefill_cache(model, P) if sem == "mask" else None
    lp = _chunk_logprobs(model, P, Y, [idxs], sem, cache)[0]
    return float(-lp.gather(-1, Y[:, None]).squeeze(-1).mean())


@torch.inference_mode()
def greedy_continuation(model, prompt_ids: torch.Tensor, m: int, eos_id: Optional[int] = None) -> torch.Tensor:
    """Reference Y: greedy, stops at EOS (EOS kept). Length m_eff = len(result)."""
    dev = next(model.parameters()).device
    P = prompt_ids.to(dev).long().flatten()[None]
    out = model.generate(input_ids=P, attention_mask=torch.ones_like(P), max_new_tokens=m,
                         do_sample=False, eos_token_id=eos_id, pad_token_id=eos_id if eos_id is not None else 0)
    return out[0, P.shape[1]:].cpu()
