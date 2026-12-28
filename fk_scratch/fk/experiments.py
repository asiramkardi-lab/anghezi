"""Remove-only thesis experiments on the rasbt-style clean-room models.

Usage:
    python -m fk.experiments --model Qwen/Qwen3-0.6B --n-items 12 \
        --out-dir fk_results/qwen3_06b

Per item the runner computes (all with physical token REMOVAL, original RoPE
positions, sink=4):
  * canonical oracle importance (remove_gap) + reference rows;
  * X1 batch-noise check (another batch size, same model/prompt);
  * X2 position-policy check (remove_gap vs remove_compact);
  * F3 sanity probes (remove top / random / bottom fraction, damage by removal);
  * all 25 KV policies from fk/kv_methods on the real prefill attention + Q/K;
  * matrix metrics: Spearman / Kendall / Recall@K / Jaccard + remove damage;
  * X5 budget sensitivity (alternate fractions) on a configurable subset;
  * X8 criterion validity: method ranking vs its remove damage;
  * X9 continuation stability (greedy vs sampled vs gold continuation).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from fk.generation import generate_text_simple_cached
from fk.methods import (METHOD_NAMES, all_method_names, capture_layers, eval_keep_sets_remove,
                        jaccard_keep, k_budget, rank_metrics, run_methods_on_layers)
from fk.models_scratch import load_model, resolve_model_dir

SUITE_PATH = Path("/home/arahnema/sources/dr/futurekl/data/test_set.jsonl")
SINK = 4


def dev_choice():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_suite(max_items: int, seed: int, skip_short_after_tok=None):
    items = []
    with open(SUITE_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    rs = np.random.RandomState(seed)
    chosen = rs.choice(len(items), size=min(max_items, len(items)), replace=False)
    return [items[int(i)] for i in chosen]


def tokenize_item(tok, item, dev, max_tokens: int):
    text = item["messages"][-1]["content"]
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = text
    ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
    if ids.shape[1] > max_tokens:
        ids = ids[:, -max_tokens:]  # thesis reference table: left truncation
    return ids.to(dev)


def eos_for(model_dir, tok):
    from fk.oracle import eos_ids_from_hf
    return eos_ids_from_hf(model_dir, tok)


def pad_continuation(y_raw: torch.Tensor, m: int, eos_ids):
    """Pad a raw continuation to m tokens and compute m_eff (EOS rule)."""
    m_eff = int(min(y_raw.shape[1], m))
    if eos_ids:
        for j, t in enumerate(y_raw[0].tolist()):
            if t in eos_ids:
                m_eff = j + 1
                break
    if y_raw.shape[1] < m:
        pad = torch.zeros((1, m - y_raw.shape[1]), dtype=y_raw.dtype, device=y_raw.device)
        y_raw = torch.cat([y_raw, pad], dim=1)
    return y_raw[:, :m], m_eff


def topk_indices(scores: np.ndarray, k: int, allowed: np.ndarray) -> np.ndarray:
    full = np.full(scores.shape[0], -np.inf, dtype=np.float64)
    full[allowed] = scores[allowed]
    k = min(int(k), int(allowed.size))
    if k <= 0:
        return np.array([], dtype=int)
    return np.sort(np.argpartition(-full, k - 1)[:k])


def oracle_kept(imp: np.ndarray, N: int, frac: float) -> np.ndarray:
    K = min(k_budget(N, frac), max(N - SINK, 1))
    sink_idx = np.arange(0, min(SINK, N))
    rest = np.arange(SINK, N)
    n_rest = max(K - len(sink_idx), 0)
    idx = np.sort(np.concatenate([sink_idx, topk_indices(imp, n_rest, rest)]))
    mask = np.zeros(N, dtype=bool)
    mask[idx] = True
    return mask


def jacc_top(a: np.ndarray, b: np.ndarray, frac: float = 0.2):
    k = max(1, int(frac * len(a)))
    ta = set(np.argsort(-a)[:k].tolist())
    tb = set(np.argsort(-b)[:k].tolist())
    return len(ta & tb) / max(1, len(ta | tb))


def safe_spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else None


@torch.no_grad()
def process_item(model, tok, item, args, rng, model_dir):
    t0 = time.time()
    dev = args.device
    ids = tokenize_item(tok, item, dev, args.max_tokens)
    N = ids.shape[1]
    if N < 24:
        return {"idx": int(item.get("idx", 0)), "category": item.get("category", ""),
                "N": int(N), "error": f"too short (N={N})"}
    m = max(4, min(args.m, int(getattr(model, "context_length", 4096)) - N - 4))
    eos = eos_for(model_dir, tok)
    from fk.oracle import generate_ref, oracle_importance
    y, m_eff = generate_ref(model, ids, m, eos)
    R = oracle_importance(model, ids, y, m_eff, mode="remove_gap",
                          batch_units=args.batch_units, return_p_ref=True)
    imp, diffs, p_ref = R.imp, R.diffs, R.p_ref
    rec = {"idx": int(item.get("idx", 0)), "category": item.get("category", ""),
           "N": int(N), "m_eff": int(m_eff), "m": int(m), "y": y[0].tolist()[:m_eff],
           "imp": [round(float(v), 6) for v in imp],
           "sum_imp": round(float(imp.sum()), 5)}

    # ---- X1 batch noise
    if args.x1:
        b2 = max(1, args.batch_units // 2)
        r_b2 = oracle_importance(model, ids, y, m_eff, mode="remove_gap", batch_units=b2)
        rec["x1"] = {"rho_batch_alt": safe_spearman(imp, r_b2.imp),
                     "rho_rank_batch_alt": safe_spearman(rankdata(imp), rankdata(r_b2.imp)),
                     "sum_ratio": round(float(r_b2.imp.sum() / max(imp.sum(), 1e-12)), 4),
                     "jaccard_top20": round(jacc_top(imp, r_b2.imp), 4),
                     "batch_alt": int(b2)}

    # ---- X2 position policy (both remove)
    if args.x2:
        rc = oracle_importance(model, ids, y, m_eff, mode="remove_compact",
                               batch_units=args.batch_units)
        rec["x2"] = {"spearman_gap_compact": safe_spearman(imp, rc.imp),
                     "kendall_gap_compact": (float(kendalltau(imp[4:], rc.imp[4:]).statistic)
                                             if N > 6 else None),
                     "jaccard_top20": round(jacc_top(imp, rc.imp), 4),
                     "sum_ratio_compact_gap": round(float(rc.imp.sum() / max(imp.sum(), 1e-12)), 4),
                     "mean_diff": round(float(np.mean(rc.imp - imp)), 5)}

    # ---- F3 sanity probes (damage by removal)
    cand = np.arange(SINK, N)
    k_rm = max(1, int(round(args.frac * N)))
    order = np.argsort(-imp[cand])
    probes = {
        "top": cand[order[:k_rm]],
        "random": cand[rng.permutation(len(cand))[:k_rm]],
        "bottom": cand[order[-k_rm:]],
    }
    probe_masks = []
    for name in ("top", "random", "bottom"):
        keep = np.ones(N, dtype=bool)
        keep[probes[name]] = False
        probe_masks.append(keep)
    ev_probe = eval_keep_sets_remove(model, ids, y, p_ref, m_eff, probe_masks)
    rec["f3"] = {}
    for j, name in enumerate(("top", "random", "bottom")):
        rec["f3"][name] = {"delta_nll_remove": round(float(ev_probe["delta_nll_remove"][j]), 5),
                           "kl_remove_mean": round(float(ev_probe["kl_remove_mean"][j]), 5),
                           "removed": int(k_rm)}

    # ---- X9 continuation stability (greedy / sampled / gold)
    if args.x9:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(args.x9_seed + int(item.get("idx", 0))))
        out_s = generate_text_simple_cached(model, ids, m, eos_token_ids=eos,
                                            temperature=0.8, generator=gen)
        y_s, m_eff_s = pad_continuation(out_s[:, N:], m, eos)
        Rs = oracle_importance(model, ids, y_s, m_eff_s, mode="remove_gap",
                               batch_units=args.batch_units)
        stab = {"spearman_greedy_sampled": safe_spearman(imp, Rs.imp),
                "jaccard_top20_greedy_sampled": round(jacc_top(imp, Rs.imp), 4)}
        gold_text = str(item.get("gold") or "").strip()
        if gold_text:
            yg_raw = tok(gold_text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            if yg_raw.shape[1] >= 2:
                yg, mm = pad_continuation(yg_raw[:, :m], m, eos)
                Rg = oracle_importance(model, ids, yg, min(m_eff, mm), mode="remove_gap",
                                       batch_units=args.batch_units)
                stab["spearman_greedy_gold"] = safe_spearman(imp, Rg.imp)
                stab["jaccard_top20_greedy_gold"] = round(jacc_top(imp, Rg.imp), 4)
                stab["spearman_sampled_gold"] = safe_spearman(Rs.imp, Rg.imp)
                stab["jaccard_top20_sampled_gold"] = round(jacc_top(Rs.imp, Rg.imp), 4)
        rec["x9"] = stab

    # ---- 25 KV policies + matrix + remove damage
    layers = capture_layers(model, ids)
    ok_keep = oracle_kept(imp, N, args.frac)
    methods = {}

    def eval_frac(frac_val: float):
        res = run_methods_on_layers(layers, N, frac=frac_val)
        names = list(res)
        keep_masks = [res[nm]["keep"] for nm in names]
        ev = eval_keep_sets_remove(model, ids, y, p_ref, m_eff, keep_masks)
        out = {}
        for j, nm in enumerate(names):
            # same as the thesis harness: constant/no-score methods fall back to
            # the keep-vote vector (flag says whether real method scores existed)
            rm = rank_metrics(imp, res[nm]["imp"], frac_val)
            ok = oracle_kept(imp, N, frac_val)
            out[nm] = {
                "spearman": rm["spearman"], "kendall": rm["kendall"],
                "recall_at_k": rm["recall_at_k"],
                "jaccard": round(jaccard_keep(res[nm]["keep"], ok), 4),
                "kept": int(res[nm]["kept_count"]),
                "budget": int(res[nm]["budget"]),
                "has_scores": bool(res[nm]["has_scores"]),
                "delta_nll_remove": round(float(ev["delta_nll_remove"][j]), 5),
                "kl_remove_mean": round(float(ev["kl_remove_mean"][j]), 5),
                "note": res[nm]["note"],
            }
        return out

    methods = eval_frac(args.frac)
    rec["methods"] = methods
    rec["oracle_kept_count"] = int(ok_keep.sum())

    # X8 criterion validity across methods of this item
    xs, ys = [], []
    for nm, mrow in methods.items():
        if mrow["has_scores"] and mrow["spearman"] is not None and np.isfinite(mrow["delta_nll_remove"]):
            xs.append(mrow["spearman"])
            ys.append(mrow["delta_nll_remove"])
    rec["x8"] = {"n_methods": len(xs),
                 "spearman_rho_vs_damage": safe_spearman(xs, ys)}

    # X5 budget sensitivity on first items
    if args.x5 and args.x5.items > 0 and args.x5.slot < args.x5.items:
        alt = {}
        for fv in (0.1, 0.3):
            alt[f"{fv:.1f}"] = eval_frac(fv)
        rec["x5_alt"] = alt
        args.x5.slot += 1

    rec["runtime_s"] = round(time.time() - t0, 2)
    return rec


def rankdata(a):
    from scipy.stats import rankdata as rd
    return rd(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-items", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--batch-units", type=int, default=16)
    ap.add_argument("--device", default=dev_choice())
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-x1", dest="x1", action="store_false")
    ap.add_argument("--no-x2", dest="x2", action="store_false")
    ap.add_argument("--no-x9", dest="x9", action="store_false")
    ap.add_argument("--no-x5", dest="x5", action="store_false")
    ap.add_argument("--x5-items", type=int, default=4)
    ap.add_argument("--x5-fracs", default="0.1,0.3")
    ap.add_argument("--x9-seed", type=int, default=1234)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    class X5Cfg:
        items = args.x5_items
        slot = 0
    args.x5 = X5Cfg() if args.x5 else None

    out_dir = Path(args.out_dir)
    item_dir = out_dir / "items"
    item_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.model.replace("/", "_").replace(".", "")
    model_dir = resolve_model_dir(args.model)
    model, cfg = load_model(args.model)
    model.to(args.device).eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    items = load_suite(args.n_items, args.seed)
    rng = np.random.default_rng(args.probe_seed)
    print(f"[{tag}] model={args.model} dtype={next(model.parameters()).dtype} "
          f"items={len(items)} max_tokens={args.max_tokens} m={args.m} frac={args.frac}", flush=True)
    t_all = time.time()
    done = 0
    for it in items:
        idx = int(it.get("idx", 0))
        fpath = item_dir / f"item_{idx}.json"
        if fpath.exists():
            print(f"[{tag}] skip existing item {idx}", flush=True)
            continue
        try:
            rec = process_item(model, tok, it, args, rng, model_dir)
        except Exception as e:
            import traceback
            traceback.print_exc()
            rec = {"idx": idx, "category": it.get("category", ""), "error": f"{type(e).__name__}: {e}"}
        fpath.write_text(json.dumps(rec, ensure_ascii=False))
        done += 1
        print(f"[{tag}] item {idx} ({rec.get('category','')}) N={rec.get('N')} m={rec.get('m_eff')} "
              f"runtime={rec.get('runtime_s')}s  [{done}/{len(items)}]  total={time.time()-t_all:.0f}s",
              flush=True)
    print(f"[{tag}] DONE in {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
