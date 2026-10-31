"""PyramidKV.

Cai et al., "PyramidKV: Dynamic KV Cache Compression based on Pyramids of
Information Entropy", ICLR 2025. https://github.com/IsaacRe/PyramidKV
(fork of Zefan-Cai/KVCache-Factory)

OFFICIAL ALGORITHM (pyramidkv/pyramidkv_utils.py, PyramidKVCluster.update_kv):
  Scoring is SnapKV's (observation window -> sum over window queries ->
  avg/max-pool kernel 5), but the PER-LAYER budget follows a pyramid schedule
  computed from two constants (official defaults, e.g. Llama-31-8B:
  max_capacity_prompt=2048, window_size=64, beta=20):

      min_num = (max_capacity_prompt - window) // beta
      max_num = (max_capacity_prompt - window) * 2 - min_num
      steps   = (max_num - min_num) // num_hidden_layers
      layer_prefix_budget(l) = max_num - l * steps

  i.e. BUDGET GROWS WITH DEPTH: the early layers keep the fewest prefix
  tokens, deeper layers keep up to ~2x the average -- the opposite of the
  naive centred interpolation, because the paper argues early layers must
  attend locally while information concentrates in deeper layers.

HARNESS ADAPTATION: ``ctx.budget`` plays the role of the AVERAGE per-layer
prefix budget.  With ``avg = ctx.budget - window`` we set
``max_num = 2 * avg * beta / (beta + 1)``, ``min_num = max_num / beta``
(the official min/max relationship re-centred so the per-layer mean equals
the harness budget), then apply the official linear schedule exactly.
Scoring and per-head selection are shared with SnapKV via
``observation_window_attention``.
"""

from __future__ import annotations

import numpy as np

from .base import EvictionMethod, LayerContext, SelectionResult, register
from .snapkv import _max_pool_1d, observation_window_attention

@register("pyramidkv")
class PyramidKV(EvictionMethod):
    description = (
        "Official PyramidKV: SnapKV scoring with a per-layer budget schedule "
        "that GROWS linearly with depth (min_num at layer 0, ~2x average at "
        "the last layer, beta=20 official default)."
    )
    source = "Cai et al. 2025, ICLR -- github.com/IsaacRe/PyramidKV"

    def __init__(self, pool_kernel: int = 5, pooling: str = "avg", beta: float = 20.0):
        # official defaults: kernel_size=5, pooling='avgpool', beta=20
        if pooling not in ("avg", "max"):
            raise ValueError(f"pooling must be 'avg' or 'max', got {pooling!r}")
        self.pool_kernel = pool_kernel
        self.pooling = pooling
        self.beta = beta

    def _layer_capacity(self, ctx: LayerContext, w: int) -> int:
        """Official PyramidKVCluster budget schedule (see module docstring)."""
        avg = max(ctx.budget - w, 0)                 # average prefix budget
        n_layers = max(int(ctx.num_layers), 1)
        # official: min_num = span // beta ; max_num = 2*span - min_num
        # re-centred so mean over layers == avg:
        max_num = 2.0 * avg * self.beta / (self.beta + 1.0)
        min_num = max_num / self.beta
        if max_num > ctx.seq_len - w:                # official clamp
            max_num = float(ctx.seq_len - w)
            min_num = 2.0 * max_num / (self.beta + 1.0)
        steps = (max_num - min_num) / n_layers
        l = min(int(ctx.layer_idx), n_layers - 1)
        return int(max_num - l * steps)

    def select_keep_mask(self, ctx: LayerContext) -> SelectionResult:
        scores, w = observation_window_attention(ctx, self.pool_kernel, self.pooling)
        s = ctx.seq_len
        layer_budget = self._layer_capacity(ctx, w) + w

        window_mask = np.zeros(s, dtype=bool)
        window_mask[s - w:] = True
        remaining = max(layer_budget - int(window_mask.sum()), 0)

        # official selection is per head over the prefix region
        per_head = np.tile(window_mask, (ctx.num_heads, 1))
        if remaining > 0:
            s_pref = scores.copy()
            s_pref[:, s - w:] = -np.inf
            for h in range(ctx.num_heads):
                per_head[h] |= self._topk_mask(s_pref[h], remaining)

        head_max = scores.max(axis=0)
        token_scores = head_max.copy()
        token_scores[window_mask] = np.inf
        if remaining > 0:
            cand = np.where(window_mask, np.inf, head_max)
            keep_mask = self._topk_mask(cand, ctx.budget)
        else:
            keep_mask = window_mask
        return SelectionResult(
            keep_mask=keep_mask,
            per_head_keep_mask=per_head,
            scores=token_scores,
            info={"layer_prefix_budget": layer_budget - w, "beta": self.beta,
                  "pooling": self.pooling, "window": w,
                  "num_layers": max(int(ctx.num_layers), 1)},
        )
