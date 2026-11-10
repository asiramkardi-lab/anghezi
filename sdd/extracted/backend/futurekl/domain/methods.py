"""T060 — ScoringMethod interface and the method registry (US4).

A method turns per-item signals into a keep-set (or a score vector) under the same
budget as the oracle. Signals available to methods WITHOUT the oracle:
  - `attn`: (N,) accumulated attention received (prefill column sums, all layers averaged)
  - `pos`:  (N,) token position
  - `n`:    prompt length
Methods registered here are model-agnostic so the bench matrix runs anywhere; published
GPU-resident methods (snapkv, quest, …) plug in later behind the same interface.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .metrics import top_indices
from .selection import budget_k

MethodKind = Literal["baseline", "ceiling", "primary", "proxy", "internal"]


@dataclass(frozen=True)
class MethodSpec:
    id: str
    label: str
    kind: MethodKind
    claim: str
    # scores(signals) -> (N,) float array, or None when the method defines no ordering
    scores: Callable[[dict], np.ndarray | None] | None = None
    # keep(signals, k) -> chosen indices; defaults to top-k over scores (sink always kept)
    keep: Callable[[dict, int], np.ndarray] | None = None


def _rand(seed: int):
    def f(sig: dict) -> np.ndarray:
        return np.random.RandomState(seed + sig["n"]).rand(sig["n"])
    return f


def _first_k(sig: dict) -> np.ndarray:
    return -np.arange(sig["n"], dtype=float)


def _last_k(sig: dict) -> np.ndarray:
    return np.arange(sig["n"], dtype=float)


def _full(sig: dict) -> np.ndarray:
    return np.ones(sig["n"])


def _attention_sum(sig: dict) -> np.ndarray:
    return np.asarray(sig["attn"], dtype=float)


def _attention_recency(sig: dict) -> np.ndarray:
    """StreamingLLM-style: recent window dominates."""
    n = sig["n"]
    return np.arange(n, dtype=float)


REGISTRY: dict[str, MethodSpec] = {
    "random": MethodSpec("random", "انتخاب تصادفی", "baseline", "کفِ مقایسه؛ هیچ هوشی ندارد."),
    "first_k": MethodSpec("first_k", "Nِ نخست", "baseline", "قاعدهٔ ترتیبیِ ساده.", scores=_first_k),
    "last_k": MethodSpec("last_k", "Nِ اخیر (trec)", "baseline", "تازگیِ ساده.", scores=_last_k),
    "full_kv": MethodSpec("full_kv", "بدونِ حذف", "ceiling", "سقفِ کیفیت؛ همه keep."),
    "h2o_prefill": MethodSpec("h2o_prefill", "H2O (تجمع attention)", "primary",
                              "ستون‌های attention در prefill؛ معادلِ سبکِ H2O.", scores=_attention_sum),
    "streaming_recency": MethodSpec("streaming_recency", "StreamingLLM ( پنجرۀ اخیر)", "primary",
                                    "پنجرۀ تازگی؛ sinkها همیشه می‌مانند.", scores=_attention_recency),
}


def keep_for(spec: MethodSpec, signals: dict, sink: int, frac: float, seed: int = 0) -> np.ndarray | None:
    """Indices a method keeps. None means 'keeps everything' (ceiling)."""
    n = signals["n"]
    if spec.id == "full_kv":
        return None
    if spec.id == "random":
        rng = np.random.RandomState(seed + n)
        cand = np.arange(sink, n)
        k = min(budget_k(n - sink, frac), len(cand))
        return np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
    assert spec.scores is not None, spec.id
    s = spec.scores(signals)
    k = min(budget_k(n - sink, frac), n - sink)
    return top_indices(s, k, candidates=np.arange(sink, n))
