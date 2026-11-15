"""3-step visual flow:  generate -> ablate-every-token -> important-tokens.

Every number is measured on the real model:
  Step 1 (generate):  model.generate (greedy or sampled) + a teacher-forced full
                      forward to capture the REAL top-k candidate distribution at
                      every generation step.
  Step 2 (ablate):    run_remove with per-token units (canonical leave-one-out) -> the real
                      D[i,k] matrix; imp_i = sum_k KL[p_ref,k || p_(-i),k] (Future-KL).
  Step 3 (important): top-K by imp (+ sinks), on the user-text tokens.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import torch

from . import config
from .oracle import SINK, run_remove

# The flow ALWAYS evaluates the effect of removing a prompt token over at least
# this many future-token steps.  STEP 1 generates up to `m` tokens; if the model
# reaches EOS earlier, the reference continuation is padded with EOS and the
# per-step KL (and the ΔNLL) are still measured over the FULL horizon — the
# steps after a premature EOS are real measurements (does the removal break the
# model's ability to continue/stop correctly), not artificial zeros.
MIN_HORIZON = 100


def _horizon(params: dict) -> int:
    """Evaluation horizon in future-token steps — never below MIN_HORIZON."""
    return max(MIN_HORIZON, int(params.get("m") or MIN_HORIZON))


def _imp_from_diffs(diffs, units, N):
    """Mean of each unit's D[i,k] row, broadcast back to the unit's token span."""
    imp = np.zeros(N, dtype=np.float64)
    for u, (s, e) in enumerate(units):
        val = float(diffs[u].sum()) / (e - s)
        imp[s:e] += val
    return imp


def _tokenize(model, tok, prompt: str):
    """Return (ids, prompt_text, user_token_mask).  user_token_mask marks the tokens
    that belong to the user's text (not the chat template wrapper)."""
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = prompt
    enc = tok(prompt_text, return_tensors="pt", return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = [tuple(o) for o in enc["offset_mapping"][0].tolist()]
    n = ids.shape[1]
    # map user text span [0, len(prompt)) onto token positions via offsets
    user_mask = np.zeros(n, dtype=bool)
    for j, (a, b) in enumerate(offsets):
        if b > a and a < len(prompt) and b > 0 and a < len(prompt):
            user_mask[j] = True
    return ids.to(torch.device(config.DEVICE)), prompt_text, user_mask, offsets


def _safe_decode(tok, tid):
    try:
        s = tok.decode([tid], skip_special_tokens=False)
    except Exception:
        s = ""
    return s


def compare_methods(params: dict) -> dict:
    """STEP 4: rank EVERY prompt token with the 21 other KV methods (same real model,
    same prompt, same greedy reference output).  Returns, per method, its per-token
    importance (normalized 0..1) and keep set, plus a per-token table of who considers
    each token important."""
    t0 = time.time()
    from . import kv_bridge
    from .kv_methods import available_methods
    from .runner import ModelManager
    model, tok = ModelManager.get(params.get("model_id") or config.DEFAULT_MODEL)
    model.to(torch.device(config.DEVICE))

    prompt = (params.get("custom_prompt") or "").strip()
    m = _horizon(params)
    frac = float(params.get("frac", 0.2))
    overrides = params.get("overrides") or {}
    names = params.get("methods") or [n for n in available_methods() if n not in ("full_kv",)]

    ids, prompt_text, user_mask, offsets = _tokenize(model, tok, prompt)
    N = min(ids.shape[1], 400)
    ids = ids[:, :N]
    user_mask = user_mask[:N]

    # same greedy reference output as the flow (deterministic)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=m,
                         do_sample=False, num_beams=1,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    y = out[:, ids.shape[1]:]
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    m_eff = y.shape[1]
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            m_eff = j + 1
            break
    if m_eff < 2:
        # The greedy reference is (almost) empty -> no continuation to score -> every
        # ΔNLL would be undefined (NaN).  Fail loudly with an actionable message.
        raise ValueError(
            "Reference generation stopped at EOS immediately, so there is no "
            "continuation to score the KV methods on. Use a longer/different prompt "
            "or another model (e.g. an instruct variant) for STEP 4.")

    # full-horizon evaluation: pad the reference continuation with EOS up to m so
    # every method and the oracle row are scored over all m (>= 100) future steps
    y = torch.cat([y, torch.full((1, m - y.shape[1]), tok.eos_token_id,
                                 device=y.device, dtype=y.dtype)], 1) if y.shape[1] < m else y[:, :m]
    resm = kv_bridge.score_kv_methods(model, ids, y, m, m, list(names), N, frac,
                                   overrides=overrides)
    methods = {r["method"]: r for r in resm["methods"]}

    # ---- our method (Future-KL oracle) as the reference row ----
    from .oracle import run_remove
    units = [(i, i + 1) for i in range(N)]
    diffs, _ = run_remove(model, ids, y, units, m, m, batch_tokens=20000, max_batch=8,
                          metric="kl")
    imp_fk = _imp_from_diffs(diffs, units, N)
    imp_fk_n = (imp_fk - imp_fk.min()) / (imp_fk.max() - imp_fk.min() or 1.0)
    keep_fk = set()
    user_idx = np.where(user_mask)[0]
    if user_idx.size:
        Kfk = max(1, int(round(frac * len(user_idx))))
        keep_fk = set(int(i) for i in user_idx[np.argsort(-imp_fk[user_idx])[:Kfk]])
        keep_fk |= set(range(min(SINK, N)))
    else:
        keep_fk = set(range(min(SINK, N)))
    our_row = {"method": "future_kl", "has_scores": True, "delta_nll": 0.0,
               "frac_used": round(frac, 3), "budget_used": None,
               "sink_used": int(SINK), "window_used": None,
               "imp": [round(float(v), 4) for v in imp_fk_n],
               "kept": [i in keep_fk for i in range(N)],
               "note": "our method (Future-KL oracle)"}

    per_method = [our_row] + [
        {"method": nm,
         "has_scores": methods[nm]["has_scores"],
         "delta_nll": methods[nm]["delta_nll"],
         "frac_used": methods[nm]["frac_used"], "budget_used": methods[nm]["budget_used"],
         "sink_used": methods[nm]["sink_used"], "window_used": methods[nm]["window_used"],
         "imp": methods[nm]["imp"],
         "kept": methods[nm]["kept"],
         "note": methods[nm].get("note", "")}
        for nm in names if nm in methods
    ]

    def tok_text(i):
        s = tok.decode([int(ids[0, i].item())], skip_special_tokens=False)
        return s if s else " "

    # per-token aggregation across the compared methods
    n_m = len(per_method)
    fk_row = next((p for p in per_method if p["method"] == "future_kl"), None)
    other_rows = [p for p in per_method if p["method"] != "future_kl"]
    attn_norm = resm.get("attn_receive_norm") or [0.0] * N
    tokens = []
    for i in range(N):
        keep_by = [p["method"] for p in per_method if p["kept"][i]]
        imps = [p["imp"][i] for p in per_method]
        max_imp = max(imps) if imps else 0.0
        # 5-dimensional per-token feature vector (all from real model measurement)
        vec = {
            "fk": round(float(fk_row["imp"][i]), 4) if fk_row else 0.0,            # our method importance
            "agree": round(len(keep_by) / max(1, n_m), 3),                          # fraction of methods that keep it
            "attn": round(float(attn_norm[i]), 4) if i < len(attn_norm) else 0.0,   # attention the model receives on it
            "pos": round(i / max(1, N - 1), 4),                                    # position in the prompt
            "other": round(max((p["imp"][i] for p in other_rows), default=0.0), 4)  # strongest OTHER method's importance
        }
        tokens.append({
            "i": i, "text": tok_text(i), "user": bool(user_mask[i]),
            "keep_count": len(keep_by), "agree": round(len(keep_by) / max(1, n_m), 3),
            "max_imp": round(float(max_imp), 4),
            "keep_by": keep_by,
            "imp": [p["imp"][i] for p in per_method],
            "vec": vec,
        })

    return {
        "N": N, "frac": frac, "m_eff": m_eff,
        "kq_source": resm.get("kq_source", ""),
        "nll_ref": resm.get("nll_ref"),
        "methods": per_method,
        "tokens": tokens,
        "runtime_s": round(time.time() - t0, 3),
    }


def _gen_tokens(model, tok, ids, mask, m):
    """Real autoregressive generation (greedy) with the given attention mask; returns the
    list of generated token strings (true token units) up to EOS."""
    out = model.generate(ids, attention_mask=mask, max_new_tokens=m, do_sample=False,
                         num_beams=1,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    y = out[:, ids.shape[1]:]
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    n = y.shape[1]
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            n = j + 1
            break
    return [tok.decode([int(t)], skip_special_tokens=False) for t in y[0, :n].tolist()]


def _ref_ids_and_meff(model, tok, ids, m):
    """Greedy reference continuation as token IDs, truncated at EOS and padded to m."""
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=m,
                         do_sample=False, num_beams=1,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    y = out[:, ids.shape[1]:]
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    m_eff = y.shape[1]
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            m_eff = j + 1
            break
    if y.shape[1] < m:
        y = torch.cat([y, torch.full((1, m - y.shape[1]), tok.eos_token_id,
                                     device=y.device, dtype=y.dtype)], 1)
    return y[:, :m], m_eff


def _nll_continuation(model, ids, y, m_eff):
    """Teacher-forced NLL (sum) of the continuation y under the given prompt."""
    seq = torch.cat([ids, y], 1)
    with torch.no_grad():
        out = model(input_ids=seq, use_cache=False)
    n_prompt = ids.shape[1]
    lp = torch.log_softmax(out.logits[:, n_prompt - 1: n_prompt - 1 + m_eff].float(), -1)
    tgt = y[0, :m_eff]
    return float(-lp[0, torch.arange(m_eff, device=lp.device), tgt].sum())


def ablate_token(params: dict) -> dict:
    """Regenerate with ONE prompt token PHYSICALLY REMOVED from the input (canonical
    `remove` semantics of the oracle — positions shift, not attention-mask eviction)
    and align it against the greedy reference output.  Also returns the quantitative
    effect of the removal on the real model: the token's Future-KL importance (sum of
    per-step KL, same quantity as STEP 2 tile colors) and the NLL increase of the
    reference continuation.  Greedy/deterministic so the diff is clean."""
    t0 = time.time()
    from .runner import ModelManager
    model, tok = ModelManager.get(params.get("model_id") or config.DEFAULT_MODEL)
    model.to(torch.device(config.DEVICE))

    prompt = (params.get("custom_prompt") or "").strip()
    m = _horizon(params)
    i = int(params.get("idx", 0))

    ids, prompt_text, user_mask, offsets = _tokenize(model, tok, prompt)
    N = min(ids.shape[1], 400)
    ids = ids[:, :N]
    i = max(0, min(i, N - 1))

    ones = torch.ones(1, N, dtype=torch.long, device=ids.device)
    ref = _gen_tokens(model, tok, ids, ones, m)
    ref_y, m_eff = _ref_ids_and_meff(model, tok, ids, m)

    # physical removal: drop the token from the sequence entirely
    ids_abl = torch.cat([ids[:, :i], ids[:, i + 1:]], 1)
    abl = _gen_tokens(model, tok, ids_abl, torch.ones_like(ids_abl), m)

    # quantitative effect on the real model (same metric as STEP 2), measured over
    # the FULL horizon m (>= 100 future steps), not just until EOS
    diffs, _ = run_remove(model, ids, ref_y, [(i, i + 1)], m, m,
                          batch_tokens=20000, max_batch=16, metric="kl")
    imp_kl = float(np.asarray(diffs[0]).sum())
    nll_full = _nll_continuation(model, ids, ref_y, m)
    nll_removed = _nll_continuation(model, ids_abl, ref_y, m)

    L = max(len(ref), len(abl))
    ref_p = ref + ["∅"] * (L - len(ref))
    abl_p = abl + ["∅"] * (L - len(abl))
    changed = [r != a for r, a in zip(ref_p, abl_p)]
    first = next((k for k, c in enumerate(changed) if c), None)
    return {
        "i": i,
        "n_prompt": N,
        "m": m,
        "m_eff": m_eff,
        "mode": "remove",
        "n_changed": sum(changed),
        "n_total": L,
        "first_changed": first,
        "identical": sum(changed) == 0,
        "ref_tokens": ref_p,
        "abl_tokens": abl_p,
        "changed": changed,
        "imp_kl": round(imp_kl, 6),
        "dnll": round(nll_removed - nll_full, 6),
        "nll_full": round(nll_full, 6),
        "nll_removed": round(nll_removed, 6),
        "runtime_s": round(time.time() - t0, 3),
    }


def _steps_from_scores(tok, scores, y, m_eff):
    """Real per-step candidate distribution: `scores` are the exact logits
    `model.generate` used at each step (post logits-processor, pre softmax), so the
    distribution is self-consistent with the actually generated tokens (for greedy,
    argmax == chosen)."""
    steps = []
    for k in range(min(m_eff, len(scores))):
        lg = scores[k][0].float()                    # [V]
        p = torch.softmax(lg, -1)
        chosen = int(y[0, k].item())
        top = torch.topk(p, 5)
        steps.append({
            "k": k + 1,
            "chosen": chosen,
            "p_chosen": round(float(p[chosen].item()), 6),
            "top5": [
                {"tok": _safe_decode(tok, int(i)), "p": round(float(pr), 6)}
                for i, pr in zip(top.indices.tolist(), top.values.tolist())
            ],
        })
    return steps


def run_flow(params: dict) -> dict:
    t0 = time.time()
    import torch
    from .runner import ModelManager
    model, tok = ModelManager.get(params.get("model_id") or config.DEFAULT_MODEL)
    model.to(torch.device(config.DEVICE))

    prompt = (params.get("custom_prompt") or "").strip()
    if not prompt:
        raise ValueError("custom_prompt is required for the flow")

    m = _horizon(params)
    temp = float(params.get("temperature", 1.0))
    do_sample = bool(params.get("do_sample", False))
    top_p = float(params.get("top_p", 1.0))
    frac = float(params.get("frac", 0.2))
    metric = params.get("metric", "kl")

    ids, prompt_text, user_mask, offsets = _tokenize(model, tok, prompt)
    N = ids.shape[1]
    N = min(N, 400)  # keep the ablation matrix small for the visual
    ids = ids[:, :N]
    user_mask = user_mask[:N]

    # ---------------- STEP 1: generate ----------------
    gen_kw = dict(attention_mask=torch.ones_like(ids), max_new_tokens=m, num_beams=1,
                  pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    if do_sample:
        gen_kw.update(do_sample=True, temperature=max(0.01, temp), top_p=min(1.0, max(0.1, top_p)))
    else:
        gen_kw.update(do_sample=False)
    gen = model.generate(ids, return_dict_in_generate=True, output_scores=True, **gen_kw)
    y = gen.sequences[:, ids.shape[1]:]
    scores = gen.scores                                        # tuple of [1, V] per step (real logits)
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    m_eff = y.shape[1]
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            m_eff = j + 1
            break
    # pad to m for a uniform shape
    if y.shape[1] < m:
        y = torch.cat([y, torch.full((1, m - y.shape[1]), tok.eos_token_id,
                                     device=y.device, dtype=y.dtype)], 1)
    steps = _steps_from_scores(tok, scores, y, m_eff)
    y_tokens = [tok.decode([int(t)], skip_special_tokens=False) for t in y[0, :m_eff].tolist()]

    # ---------------- STEP 2: ablate every prompt token (real leave-one-out) ----------------
    units = [(i, i + 1) for i in range(N)]
    # full-horizon evaluation: importance sums ALL m (>= 100) future steps of the
    # EOS-padded reference continuation, never truncated at the first EOS.
    # max_batch=8 keeps the [B, m, V] log-softmax tensor bounded for large vocab + m=100.
    diffs, _ = run_remove(model, ids, y, units, m, m, batch_tokens=20000, max_batch=8,
                          metric=metric)
    imp = _imp_from_diffs(diffs, units, N)                    # [N]
    imp_n = (imp - imp.min()) / (imp.max() - imp.min() or 1.0)

    # ---------------- STEP 3: important tokens (top-K on user text + sinks) ----------------
    user_idx = np.where(user_mask)[0]
    K = max(1, int(round(frac * max(1, len(user_idx)))))
    sink_set = set(range(min(SINK, N)))
    if user_idx.size:
        top = user_idx[np.argsort(-imp[user_idx])[:K]]
        keep = sorted(set(int(i) for i in top) | sink_set)
    else:
        keep = sorted(sink_set)
    keep_set = set(keep)

    ranked = sorted(range(N), key=lambda i: -imp[i])

    def tok_text(i):
        s = tok.decode([int(ids[0, i].item())], skip_special_tokens=False)
        return s if s else " "

    return {
        "model_id": params.get("model_id") or config.DEFAULT_MODEL,
        "prompt": prompt,
        "N": N,
        "prompt_tokens": [
            {"i": i, "text": tok_text(i), "user": bool(user_mask[i]),
             "imp": round(float(imp[i]), 6), "imp_n": round(float(imp_n[i]), 6),
             "kept": i in keep_set, "sink": i in sink_set,
             "curve": [round(float(v), 6) for v in diffs[i][:m]]}
            for i in range(N)
        ],
        "generation": {
            "m": m, "m_eff": m_eff, "do_sample": do_sample,
            "temperature": temp, "top_p": top_p,
            "text": "".join(y_tokens),
            "tokens": y_tokens,
            "steps": steps,
        },
        "ablation": {
            "metric": metric, "m_eff": m_eff, "steps_evaluated": m,
            "imp": [round(float(v), 6) for v in imp],
            "imp_n": [round(float(v), 6) for v in imp_n],
            "total_imp": round(float(imp.sum()), 6),
        },
        "important": {
            "frac": frac, "K": K,
            "keep": sorted(keep_set),
            "ranked": [{"i": i, "imp": round(float(imp[i]), 6)} for i in ranked[:20]],
        },
        "runtime_s": round(time.time() - t0, 3),
    }