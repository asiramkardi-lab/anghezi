#!/usr/bin/env python
"""Quantify the packed-sequence bug on the REAL judge path (review round-11).

For each suite prompt we compute the canonical per-token importance with
  * imp_old : legacy fwd()  (gapped position_ids, no attention_mask)
  * imp_new : guarded fwd() (explicit all-ones mask; current code)
  * imp_ev  : run_evict     (mask-based, never affected)
and report how far apart they are: Spearman(old,new), position correlation
under each (the X2 headline quantity), and remove-vs-evict agreement.
"""
import json
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, "backend")
from app import config, oracle, paper_bench  # noqa: E402
from app.oracle import generate_ref, make_units, run_evict, run_remove, truncate_ids  # noqa: E402

SINK = 4


def _fwd_legacy(model, keep=None, **kw):
    """The pre-round-11 fwd(): no packed-sequence guard."""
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


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cap", type=int, default=384)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--out", default="results/remove_guard_effect.json")
    args = ap.parse_args()

    guarded = oracle.fwd
    prompts = paper_bench._suite_prompts(args.n, args.seed)
    rows = []
    for pr in prompts:
        from app.runner import ModelManager as ModelStore
        model, tok = ModelStore.get(config.DEFAULT_MODEL)
        dev = next(model.parameters()).device
        prompt_text = (tok.apply_chat_template([{"role": "user", "content": pr["text"]}],
                                               tokenize=False, add_generation_prompt=True)
                       if getattr(tok, "chat_template", None) else pr["text"])
        ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
        ids = truncate_ids(ids, args.cap, config.TRUNCATE_SIDE).to(dev)
        N = ids.shape[1]
        cfg_max = oracle.config_max_len(model.config)
        m = max(4, min(args.m, config.MAX_M, cfg_max - N - 4))
        y, m_eff = generate_ref(model, tok, ids, m)
        units = make_units(N, 0)[1]

        oracle.fwd = _fwd_legacy
        d_old, _ = run_remove(model, ids, y, units, m, m_eff,
                              config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH)
        oracle.fwd = guarded
        d_new, _ = run_remove(model, ids, y, units, m, m_eff,
                              config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH)
        d_ev, _ = run_evict(model, ids, y, units, m, m_eff,
                            config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH)

        def imp(d):
            v = np.zeros(N)
            for u, (s, e) in enumerate(units):
                v[s:e] += float(np.asarray(d)[u].sum()) / (e - s)
            return v

        io, iN, ie = imp(d_old), imp(d_new), imp(d_ev)
        pos = np.arange(N, dtype=float)
        s = slice(SINK, None)
        rows.append({
            "idx": pr["idx"], "N": int(N),
            "rho_old_new": float(spearmanr(io[s], iN[s]).statistic),
            "rho_old_evict": float(spearmanr(io[s], ie[s]).statistic),
            "rho_new_evict": float(spearmanr(iN[s], ie[s]).statistic),
            "rho_old_pos": float(spearmanr(io[s], pos[s]).statistic),
            "rho_new_pos": float(spearmanr(iN[s], pos[s]).statistic),
            "maxdiff": float(np.abs(io[s] - iN[s]).max()),
            "mean_old": float(io[s].mean()), "mean_new": float(iN[s].mean()),
            "overlap_topK": float(len(set(np.argsort(-io[s])[:20]) &
                                        set(np.argsort(-iN[s])[:20])) / 20),
        })
        print(json.dumps(rows[-1]), flush=True)

    def agg(k):
        v = [r[k] for r in rows]
        return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    summary = {k: agg(k) for k in ["rho_old_new", "rho_old_evict", "rho_new_evict",
                                   "rho_old_pos", "rho_new_pos", "overlap_topK", "mean_old",
                                   "mean_new"]}
    out = {"model": config.DEFAULT_MODEL, "n": len(rows), "seed": args.seed,
           "cap": args.cap, "m": args.m, "summary": summary, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
