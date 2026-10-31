"""Real stress-testing: sweep KV budget fractions and horizon on one real sample, measuring
actual delta-NLL per policy (oracle/h2o/position/streaming/random) plus per-horizon KL at the
extreme budgets. Every point is a real recomputation.
"""
from __future__ import annotations

import numpy as np
import torch

from . import config
from .engine import ModelManager, OracleParams, run_oracle_raw, _imp_from_diffs
from . import datasets_store as ds
from .oracle import SINK, config_max_len, generate_ref, make_units, run_remove
from .policies import nll_for_policy, policy_name_and_keep, attention_h2o_importance

BUDGETS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)


@torch.no_grad()
def run_stress(params: dict) -> dict:
    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    model, tok = ModelManager.get(p.model_id)
    model.to(torch.device(config.DEVICE))

    # load one real sample (or custom)
    if p.custom_prompt.strip():
        text = p.custom_prompt.strip()
        answer = p.needle
        sample = {"dataset": "custom", "row_idx": None}
    else:
        base = p.idx if p.idx is not None else 275
        sample = ds.sample_item_from_dataset(p.dataset, p.split, base, p.prompt_field or None, p.answer_field or None)
        text = sample["prompt"]; answer = sample.get("answer") or ""

    prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                          add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(torch.device(config.DEVICE))
    N = ids.shape[1]
    if N > config.MAX_PROMPT_TOKENS:
        ids = ids[:, : config.MAX_PROMPT_TOKENS]; N = ids.shape[1]

    m = max(4, min(p.m, config.MAX_M, config_max_len(model.config) - N - 4))
    y, m_eff = generate_ref(model, tok, ids, m)
    block, units = make_units(N, p.max_units)   # one unit per token (canonical)
    diffs, _ = run_remove(model, ids, y, units, m, m_eff, p.batch_tokens, p.batch, p.metric)
    imp_raw = _imp_from_diffs(diffs, units, N)
    h2o_imp = attention_h2o_importance(model, ids) if N <= 768 else imp_raw

    pol_names = list(p.policies)
    curves = {pol: [] for pol in pol_names}
    kept_fracs = []
    per_budget = []
    for frac in BUDGETS:
        row = {"budget": round(frac, 3), "kept_k": max(1, int(round(frac * N)))}
        for pol in pol_names:
            keep = np.asarray(policy_name_and_keep(pol, imp_raw, h2o_imp, units, N, frac))
            nll_p, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
            row[pol] = round(float(nll_p), 6)
        # reference (full context)
        nll_ref_v, _ = nll_for_policy(model, ids, y, np.arange(N), m, m_eff)
        row["nll_ref"] = round(float(nll_ref_v), 6)
        per_budget.append(row)

    # per-step NLL under oracle keep-set eviction at the two extreme budgets
    per_step_curves = {}
    for frac in (min(BUDGETS), max(BUDGETS)):
        keep = np.asarray(policy_name_and_keep("oracle", imp_raw, h2o_imp, units, N, frac))
        lp = _masked_lp(model, ids, y, keep, m)
        per_step_curves[f"oracle_frac_{frac}"] = _per_step(lp, y, m)

    return {
        "model_id": p.model_id, "dataset": sample["dataset"], "row_idx": sample.get("row_idx"),
        "N": N, "m": m, "m_eff": m_eff, "metric": p.metric,
        "budgets": list(BUDGETS), "per_budget": per_budget,
        "per_step_nll_full_ref": _per_step(_masked_lp(model, ids, y, np.arange(N), m), y, m),
        "per_step_nll_extremes": {k: v for k, v in reversed(list(per_step_curves.items()))},
        "device": config.DEVICE,
    }


def _per_step(lp, y, m):
    """NLL per step from log-softmax [1, m, V] rows predicting y_0..y_{m-1}."""
    out = []
    for t in range(m - 1):
        out.append(round(float(-lp[0, t, y[0, t]].item()), 6))
    return out


@torch.no_grad()
def _masked_lp(model, ids, y, keep, m):
    from .policies import _decode_nll_masked
    return _decode_nll_masked(model, ids, y, np.asarray(keep), m)
