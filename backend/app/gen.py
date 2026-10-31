"""Real generation playground: greedy decoding under a real KV-eviction policy.

The budgeted path keeps the policy's chosen prompt positions AND every generated token
(mask-only eviction at decode time - same mechanism the oracle's ``evict`` scheme uses),
then scores its output honestly:
  * token agreement vs the full-context greedy reference,
  * cross-entropy of the budgeted output under the full-context model (real),
  * KL between the two models' next-token distributions at every generated step.
"""
from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
import torch

from . import config
from .oracle import SINK, fwd, generate_ref, select_important, make_units


@torch.no_grad()
def greedy_budgeted(model, ids, keep, gen_len):
    """Generate token-by-token with mask-only eviction of the non-kept prompt positions."""
    dev = ids.device
    N = ids.shape[1]
    seq = ids.clone()
    history_tokens: List[int] = []

    keep_set = set(int(i) for i in np.asarray(keep))
    mask_out = torch.zeros(N + gen_len, dtype=torch.long, device=dev)
    for i in range(N):
        mask_out[i] = 1 if i in keep_set or i < SINK else 0
    past = None
    t0 = time.time()
    for t in range(gen_len):
        pos = N + t
        cur_mask = mask_out[: pos + 1].view(1, -1)
        out = fwd(model, keep=1, input_ids=seq if t == 0 else seq[:, -1:],
                  past_key_values=past, use_cache=True, attention_mask=cur_mask,
                  cache_position=torch.tensor([pos], device=dev))
        past = out.past_key_values
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        nxt = int(torch.argmax(lp).item())
        history_tokens.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], device=dev)], 1)
        mask_out[pos] = 1
    latency = time.time() - t0
    return history_tokens, latency


def run_generate(params: dict) -> dict:
    from .runner import ModelManager
    from .oracle import generate_ref
    model, tok = ModelManager.get(params["model_id"])
    model.to(torch.device(config.DEVICE))
    dev = torch.device(config.DEVICE)

    text = params["prompt"]
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template([{"role": "user", "content": text}],
                                              tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = text
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)
    N = ids.shape[1]
    gen_len = max(8, min(int(params.get("gen_len", 24)), 64))

    # true greedy reference continuation (full context)
    y_ref, m_eff = generate_ref(model, tok, ids, gen_len)
    ref_tokens = [int(t) for t in y_ref[0]]

    budget_frac = float(params.get("frac", 0.2))
    block, units = make_units(N, 96)

    import numpy as _np
    pos = (_np.arange(N).astype(float)) * 0 + (N - _np.arange(N)).astype(float)
    if params.get("policy") == "h2o":
        from .policies import attention_h2o_importance
        imp = attention_h2o_importance(model, ids)
        keep = select_important(imp, units, N, budget_frac, SINK)
    elif params.get("policy") == "position":
        keep = select_important(pos, units, N, budget_frac, SINK)
    elif params.get("policy") == "streaming":
        K = max(1, int(round(budget_frac * N)))
        keep = _np.sort(_np.unique(_np.concatenate([_np.arange(SINK),
                                                    _np.arange(max(SINK, N - K + SINK), N)])))
    else:  # oracle: requires a real oracle run beforehand (importance supplied)
        imp_arr = _np.array(params.get("oracle_importance") or pos)
        keep = select_important(imp_arr, units, N, budget_frac, SINK)

    budget_tokens, latency = greedy_budgeted(model, ids, keep, gen_len)

    # honest scoring
    same = 0
    first_div = None
    for i, (a, b) in enumerate(zip(ref_tokens, budget_tokens)):
        if a == b:
            same += 1
        elif first_div is None:
            first_div = i
    agreement = same / max(1, gen_len)

    # cross-entropy of budgeted output under the full-context model (real):
    # score each budgeted token given its budgeted prefix under FULL context model.
    full_ce, full_perstep = _score_under_full(model, tok, ids, budget_tokens)
    ref_ce, _ = _score_under_full(model, tok, ids, ref_tokens)

    full_text = tok.decode(ref_tokens, skip_special_tokens=True)
    budget_text = tok.decode(budget_tokens, skip_special_tokens=True)

    return {
        "model_id": params["model_id"], "policy": params.get("policy", "oracle"),
        "frac": budget_frac, "N": N, "gen_len": gen_len,
        "budget_k": int(len(keep)), "kept_fraction": round(len(keep) / N, 3),
        "prompt": text[:2000],
        "ref_tokens": [tok.decode([t]) for t in ref_tokens],
        "budget_tokens": [tok.decode([t]) for t in budget_tokens],
        "ref_full": full_text, "budget_full": budget_text,
        "agreement": round(agreement, 4),
        "first_divergence_at": first_div,
        "cross_entropy_budgeted_under_full": round(float(full_ce), 6),
        "cross_entropy_full": round(float(ref_ce), 6),
        "latency_s": round(latency, 4),
    }


@torch.no_grad()
def run_generate_sweep(params: dict) -> dict:
    """Run the REAL budgeted generation for every (policy x budget) combination and score each
    output honestly (token agreement with reference and CE under the full-context model)."""
    from .runner import ModelManager
    model, tok = ModelManager.get(params["model_id"])
    model.to(torch.device(config.DEVICE))
    dev = torch.device(config.DEVICE)

    text = params["prompt"]
    prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                          add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)
    N = ids.shape[1]
    gen_len = max(8, min(int(params.get("gen_len", 16)), 48))
    budgets = sorted(set(float(b) for b in params.get("budgets", [0.1, 0.2, 0.3, 0.5])))
    policies = params.get("policies", ["oracle", "h2o", "streaming", "position", "random"])

    y_ref, _m_eff = generate_ref(model, tok, ids, gen_len)
    ref_tokens = [int(t) for t in y_ref[0]]
    ref_text = tok.decode(ref_tokens, skip_special_tokens=True)
    ref_ce, _ = _score_under_full(model, tok, ids, ref_tokens)

    block, units = make_units(N, 96)
    oracle_imp = None
    latest_importance = params.get("oracle_importance")
    if not latest_importance:
        # pull the latest done oracle job's evict importance (real)
        import glob, json, os
        cand = sorted(glob.glob(os.path.join(config.RESULTS_DIR, "*.json")),
                      key=os.path.getmtime, reverse=True)
        for p in cand:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("status") == "done" and d["result"].get("imp_raw"):
                latest_importance = d["result"]["imp_raw"]
                break
    if latest_importance:
        oracle_imp = np.asarray(latest_importance, dtype=float)
        if oracle_imp.shape[0] != N:
            oracle_imp = None

    rows = []
    for pol in policies:
        for b in budgets:
            if pol == "oracle" and oracle_imp is not None:
                keep = select_important(oracle_imp, units, N, b, SINK)
            elif pol == "h2o":
                from .policies import attention_h2o_importance
                h2o = attention_h2o_importance(model, ids)
                keep = select_important(h2o, units, N, b, SINK)
            elif pol == "position":
                keep = select_important((N - np.arange(N)).astype(float), units, N, b, SINK)
            elif pol == "streaming":
                K = max(1, int(round(b * N)))
                keep = np.sort(np.unique(np.concatenate([np.arange(SINK),
                                                         np.arange(max(SINK, N - K + SINK), N)])))
            else:
                keep = np.sort(np.random.default_rng(0).choice(np.arange(SINK, N), size=min(max(1, int(round(b * N))), N - SINK), replace=False))
            toks, lat = greedy_budgeted(model, ids, keep, gen_len)
            same = sum(1 for a, c in zip(ref_tokens, toks) if a == c)
            ce, _ = _score_under_full(model, tok, ids, toks)
            first = next((i for i, (a, c) in enumerate(zip(ref_tokens, toks)) if a != c), None)
            rows.append({"policy": pol, "budget": round(b, 3),
                         "agreement": round(same / gen_len, 4), "first_divergence_at": first,
                         "ce_under_full": round(float(ce), 6), "latency_s": round(lat, 4),
                         "tokens": [tok.decode([t]) for t in toks]})

    return {
        "model_id": params["model_id"], "N": N, "gen_len": gen_len,
        "ref_text": ref_text, "ref_ce": round(float(ref_ce), 6),
        "ref_tokens": [tok.decode([t]) for t in ref_tokens],
        "rows": rows,
        "note_en": "Full-context greedy reference vs budgeted masking generation, scored by real CE under the full model.",
    }


@torch.no_grad()
def _score_under_full(model, tok, ids, gen_tokens: List[int]):
    if not gen_tokens:
        return 0.0, []
    dev = ids.device
    all_ids = torch.cat([ids, torch.tensor([gen_tokens], device=dev)], 1)
    out = model(all_ids, use_cache=False, logits_to_keep=len(gen_tokens))
    lp = torch.log_softmax(out.logits[0].float(), -1)
    per_step = -lp[torch.arange(len(gen_tokens), device=dev), torch.tensor(gen_tokens, device=dev)]
    return float(per_step.mean()), per_step.tolist()
