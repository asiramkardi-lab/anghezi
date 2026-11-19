"""Verification tab - real adaptions of old/newSunnet/verification/*.py driven by the live oracle.

  sanity        : group-removal probes (top/random/bottom 20% units removed) -> real delta-NLL
  stability     : oracle ranking stability w.r.t. the continuation Y (greedy vs sampled vs gold)
  cross_model   : oracle ranking agreement between two models on the same sample (Spearman/Jaccard)
All numbers are recomputed from real logits; none are placeholders.
"""
from __future__ import annotations

import statistics
from typing import List, Optional

import numpy as np
import torch

from . import config
from .oracle import SINK, config_max_len, generate_ref, make_units, run_remove, select_important
from .policies import attention_h2o_importance, jaccard, nll_for_policy, policy_name_and_keep


def _load_sample(p, dev):
    from .engine import ModelManager, _load_custom_or_dataset, OracleParams
    model, tok = ModelManager.get(p.model_id)
    model.to(dev)
    sample, text, prompt_text, _ = _load_custom_or_dataset(p, tok)
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)
    N = ids.shape[1]
    if N > config.MAX_PROMPT_TOKENS:
        ids = ids[:, :config.MAX_PROMPT_TOKENS]
        N = ids.shape[1]
    return model, tok, sample, ids, N


def _oracle_imp(model, ids, y, m, m_eff, max_units=2048):
    """Canonical Idea-6 labels: physical per-token removal, imp = SUM_k KL(p_k||q_k)."""
    from .engine import _imp_from_diffs
    N = ids.shape[1]
    _, units = make_units(N, min(N, max_units))   # one unit per token (canonical)
    diffs, _ = run_remove(model, ids, y, units, m, m_eff,
                          config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH, "kl")
    return _imp_from_diffs(diffs, units, N)


@torch.no_grad()
def run_sanity(params: dict) -> dict:
    from .engine import ModelManager, OracleParams
    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    dev = torch.device(config.DEVICE)
    model, tok, sample, ids, N = _load_sample(p, dev)
    m = max(4, min(int(params.get("m", 12)), config_max_len(model.config) - N - 4))
    y, m_eff = generate_ref(model, tok, ids, m)
    imp = _oracle_imp(model, ids, y, m, m_eff)
    _, units = make_units(N, min(N, 2048))

    # unit-level importance = mean token importance within the unit
    u_imp = np.array([imp[a:b].mean() for a, b in units])
    K = max(1, int(round(params.get("fraction", 0.2) * len(units))))
    if len(units) > 0:
        order = np.argsort(-u_imp)
        probes = {
            "top_20pct": np.concatenate([units[i] for i in order[:K]]),
            "random_20pct": np.concatenate([units[i] for i in np.random.default_rng(0).permutation(len(units))[:K]]),
            "bottom_20pct": np.concatenate([units[i] for i in order[-K:]]),
        }
    else:
        probes = {"top_20pct": np.array([], int), "random_20pct": np.array([], int), "bottom_20pct": np.array([], int)}
    all_idx = np.arange(N)
    rows = []
    nll_ref, _ = nll_for_policy(model, ids, y, all_idx, m, m_eff)
    for name, removed in probes.items():
        keep = np.setdiff1d(all_idx, removed, assume_unique=True)
        nll, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
        rows.append({"probe": name, "tokens_removed": int(len(removed)),
                     "nll_after_removal": round(float(nll), 6),
                     "delta_nll": round(float(nll - nll_ref), 6)})
    return {"model_id": p.model_id, "dataset": sample["dataset"], "row_idx": sample.get("row_idx"),
            "N": N, "m": m, "fraction": params.get("fraction", 0.2),
            "nll_ref": round(float(nll_ref), 6), "probes": rows, "device": config.DEVICE}


@torch.no_grad()
def run_stability(params: dict) -> dict:
    from scipy.stats import spearmanr
    from .engine import ModelManager, OracleParams
    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    dev = torch.device(config.DEVICE)
    model, tok, sample, ids, N = _load_sample(p, dev)
    m = max(4, min(int(params.get("m", 12)), config_max_len(model.config) - N - 4))

    # three reference continuations: greedy / sampled / gold(answer-derived)
    y_greedy, m_eff = generate_ref(model, tok, ids, m)
    # sampled continuation via multinomial decoding (temperature 0.8) for another m steps
    ys = ids.clone()
    for _ in range(m):
        lg = model(ys).logits[:, -1].float()
        probs = torch.softmax(lg / 0.8, -1)
        nxt = torch.multinomial(probs.squeeze(0), 1)
        ys = torch.cat([ys, nxt[None]], 1)
    y_sampled = ys[:, N:N + m]
    gold_text = (sample.get("answer") or "").strip()
    y_gold = None
    if gold_text:
        y_gold = tok(gold_text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)[:, :m]
    if y_gold is None or y_gold.shape[1] < 4:
        y_gold = y_greedy

    vers = {"greedy": y_greedy, "sampled": y_sampled, "gold": y_gold}
    imps = {}
    for name, yv in vers.items():
        yv = yv.to(dev)
        mm = yv.shape[1]
        _, units = make_units(N, min(N, 2048))   # one unit per token (canonical)
        diffs, _ = run_remove(model, ids, yv, units, mm, m_eff, config.DEFAULT_BATCH_TOKENS,
                              config.DEFAULT_BATCH, "kl")
        from .engine import _imp_from_diffs
        imps[name] = _imp_from_diffs(diffs, units, N)

    pairs = []
    _top = lambda a: np.argsort(-a)[: max(1, int(0.2 * N))]
    for a, b in [("greedy", "sampled"), ("greedy", "gold"), ("sampled", "gold")]:
        r, pv = spearmanr(imps[a], imps[b])
        pairs.append({"pair": f"{a}_vs_{b}", "spearman": round(float(r), 4),
                      "p": round(float(pv), 5),
                      "jaccard_top20": round(jaccard(_top(imps[a]), _top(imps[b])), 4)})
    return {"model_id": p.model_id, "dataset": sample["dataset"], "row_idx": sample.get("row_idx"),
            "N": N, "m": m, "pairs": pairs,
            "imps": {k: [round(float(x), 5) for x in v] for k, v in imps.items()},
            "device": config.DEVICE}


@torch.no_grad()
def run_cross_model(params: dict) -> dict:
    from scipy.stats import spearmanr
    from .engine import ModelManager, _load_custom_or_dataset, OracleParams
    dev = torch.device(config.DEVICE)
    a = params.get("model_a") or config.DEFAULT_MODEL
    b = params.get("model_b") or "google/gemma-3-4b-pt"

    def once(mid):
        p = OracleParams(model_id=mid, dataset=params.get("dataset", "allenai/openbookqa"),
                         split=params.get("split", "test"),
                         idx=params.get("row_idx"), scheme="remove", metric="kl",
                         frac=0.2, m=int(params.get("m", 12)))
        model, tok = ModelManager.get(mid)
        model.to(dev)
        sample, text, prompt_text, _ = _load_custom_or_dataset(p, tok)
        ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)
        N = ids.shape[1]
        if N > 1024:
            ids = ids[:, :1024]; N = ids.shape[1]
        y, m_eff = generate_ref(model, tok, ids, min(int(params.get("m", 100)), config.MAX_M))
        mm = y.shape[1]
        imp = _oracle_imp(model, ids, y, mm, m_eff)
        return N, imp, sample
    Na, imp_a, sample = once(a)
    Nb, imp_b, sb = once(b)
    n = min(len(imp_a), len(imp_b))
    r, pv = spearmanr(imp_a[:n], imp_b[:n])
    _top = lambda v: np.argsort(-np.asarray(v))[: max(1, int(0.2 * n))][:n]
    row = {"model_a": a, "model_b": b, "N_a": Na, "N_b": Nb,
           "spearman": round(float(r), 4), "p": round(float(pv), 4),
           "jaccard_top20": round(jaccard(_top(imp_a), _top(imp_b)), 4),
           "dataset": sample["dataset"]}
    return {**row, "device": config.DEVICE}


# --------------------------------------------------------------------------------------
# Suite-based batch modes — faithful ports of old/newSunnet/verification/{sanity_check,
# multi_y_stability,cross_model_check}.py: many suite items, per-item rows, Wilcoxon
# paired tests, category breakdown and a final verdict. Units are canonical per-token.
# --------------------------------------------------------------------------------------
import json as _json


def _suite_items(params: dict) -> List[dict]:
    """Deterministic random subset of suite.jsonl (same sampling as paper_bench)."""
    from . import suite_store
    category = str(params.get("category", "") or "")
    n_items = int(params.get("n_items", 10))
    seed = int(params.get("seed", 11))
    items = []
    with open(suite_store.SUITE_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                it = _json.loads(line)
                if category and it.get("category", "") != category:
                    continue
                items.append(it)
    if not items:
        raise ValueError(f"no suite items for category={category!r}")
    rng = np.random.RandomState(seed)
    idxs = rng.choice(len(items), size=min(n_items, len(items)), replace=False)
    return [items[int(i)] for i in idxs]


def _item_ids(tok, item: dict, dev, max_tokens: int, raw: bool = False):
    text = item["messages"][-1]["content"]
    prompt_text = (text if raw or not getattr(tok, "chat_template", None)
                   else tok.apply_chat_template([{"role": "user", "content": text}],
                                                tokenize=False, add_generation_prompt=True))
    ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
    from .oracle import truncate_ids          # [v2] side controlled by FUTUREKL_TRUNCATE_SIDE
    return truncate_ids(ids, max_tokens, config.TRUNCATE_SIDE).to(dev)


def _wilcoxon(x, y):
    try:
        from scipy.stats import wilcoxon
        if len(x) < 2:
            return None
        st, pv = wilcoxon(x, y, alternative="greater")
        return round(float(pv), 6)
    except Exception:
        return None


@torch.no_grad()
def run_sanity_suite(params: dict) -> dict:
    """Port of sanity_check.py: per suite item remove top/random/bottom fraction of
    tokens (by canonical oracle importance, sink tokens protected) and measure real
    delta-NLL on the greedy reference continuation. Old script read npz matrices;
    here the live canonical oracle recomputes everything."""
    model_id = params.get("model_id") or config.DEFAULT_MODEL
    fraction = float(params.get("fraction", 0.2))
    m_req = int(params.get("m", 24))
    max_tokens = int(params.get("max_tokens", 256))
    dev = torch.device(config.DEVICE)
    from .engine import ModelManager
    model, tok = ModelManager.get(model_id)
    model.to(dev)
    cfg_max = config_max_len(model.config)
    rng = np.random.default_rng(int(params.get("probe_seed", 0)))

    rows = []
    for item in _suite_items(params):
        try:
            ids = _item_ids(tok, item, dev, max_tokens)
            N = ids.shape[1]
            if N < 24:
                raise ValueError(f"too short (N={N})")
            m = max(4, min(m_req, config.MAX_M, cfg_max - N - 4))
            y, m_eff = generate_ref(model, tok, ids, m)
            imp = _oracle_imp(model, ids, y, m, m_eff)
            all_idx = np.arange(N)
            nll_ref, _ = nll_for_policy(model, ids, y, all_idx, m, m_eff)
            cand = np.arange(SINK, N)                      # sink tokens protected
            k = max(1, int(round(fraction * N)))
            order = np.argsort(-imp[cand])
            probes = {
                "top": cand[order[:k]],
                "random": cand[rng.permutation(len(cand))[:k]],
                "bottom": cand[order[-k:]],
            }
            row = {"idx": int(item.get("idx", 0)), "category": item.get("category", ""),
                   "N": N, "removed": int(k), "nll_ref": round(float(nll_ref), 5)}
            for name, removed in probes.items():
                keep = np.setdiff1d(all_idx, removed, assume_unique=True)
                nll, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
                row[f"delta_{name}"] = round(float(nll - nll_ref), 5)
            rows.append(row)
        except Exception as e:            # keep going: report per-item failures
            rows.append({"idx": int(item.get("idx", 0)), "category": item.get("category", ""),
                         "error": str(e)[:200]})

    ok = [r for r in rows if "error" not in r]
    if not ok:
        return {"model_id": model_id, "rows": rows, "error": "no usable items"}
    t = np.array([r["delta_top"] for r in ok])
    rd = np.array([r["delta_random"] for r in ok])
    b = np.array([r["delta_bottom"] for r in ok])

    def _stats(a):
        return {"mean": round(float(a.mean()), 5), "median": round(float(np.median(a)), 5),
                "n_worse": int((a > 0).sum())}

    pairs = {"top_vs_random": {"mean_diff": round(float((t - rd).mean()), 5),
                               "wins": int((t > rd).sum()), "n": len(ok),
                               "wilcoxon_p_greater": _wilcoxon(t, rd)},
             "random_vs_bottom": {"mean_diff": round(float((rd - b).mean()), 5),
                                  "wins": int((rd > b).sum()), "n": len(ok),
                                  "wilcoxon_p_greater": _wilcoxon(rd, b)},
             "top_vs_bottom": {"mean_diff": round(float((t - b).mean()), 5),
                               "wins": int((t > b).sum()), "n": len(ok),
                               "wilcoxon_p_greater": _wilcoxon(t, b)}}
    mt, mr = float(t.mean()), float(rd.mean())
    p_tr = pairs["top_vs_random"]["wilcoxon_p_greater"]
    if mt > 0 and mr >= -1e-9 and mt > 1.5 * max(mr, 1e-9) and (p_tr is None or p_tr < 0.05):
        verdict = "strong"
    elif mt > mr and mt > 0:
        verdict = "weak"
    else:
        verdict = "none"
    # [v2] The legacy rule above still contains the old "top > 1.5 x random" criterion and never checks
    # random > bottom (the thesis text says that rule was dropped). Keep it as ``verdict`` for comparability
    # and add the rule the thesis describes as ``verdict_v2``:
    #   strong = order top > random > bottom holds AND both one-sided Wilcoxon tests are significant after Holm
    #   weak   = order holds but not significant;  none = otherwise
    p_rb = pairs["random_vs_bottom"]["wilcoxon_p_greater"]
    order_ok = float(t.mean()) > float(rd.mean()) > float(b.mean())
    ps = sorted([x for x in (p_tr, p_rb) if x is not None])
    holm_ok = bool(len(ps) == 2 and min(1.0, 2 * ps[0]) < 0.05 and max(min(1.0, 2 * ps[0]), ps[1]) < 0.05)
    verdict_v2 = "strong" if (order_ok and holm_ok) else ("weak" if order_ok else "none")
    cats: dict = {}
    for r in ok:
        c = cats.setdefault(r["category"], {"n": 0, "top_sum": 0.0, "rand_sum": 0.0, "bot_sum": 0.0})
        c["n"] += 1
        c["top_sum"] += r["delta_top"]; c["rand_sum"] += r["delta_random"]; c["bot_sum"] += r["delta_bottom"]
    per_category = {k: {"n": v["n"],
                        "mean_top": round(v["top_sum"] / v["n"], 5),
                        "mean_random": round(v["rand_sum"] / v["n"], 5),
                        "mean_bottom": round(v["bot_sum"] / v["n"], 5)}
                    for k, v in sorted(cats.items())}
    return {"mode": "sanity_suite", "model_id": model_id,
            "category": params.get("category", ""), "fraction": fraction,
            "nll_metric": "kl-oracle canonical, per-token units, SINK protected",
            "top": _stats(t), "random": _stats(rd), "bottom": _stats(b),
            "pairs": pairs, "verdict": verdict, "verdict_legacy_1p5x": verdict, "verdict_v2": verdict_v2,
            "per_category": per_category,
            "rows": rows, "device": config.DEVICE}


@torch.no_grad()
def run_stability_suite(params: dict) -> dict:
    """Port of multi_y_stability.py: for each suite item compute oracle importance under
    three reference continuations (greedy / temperature-0.8 sampled / gold answer) and
    measure Spearman + Jaccard(top-20%) agreement between the resulting rankings."""
    from scipy.stats import spearmanr
    model_id = params.get("model_id") or config.DEFAULT_MODEL
    m_req = int(params.get("m", 24))
    max_tokens = int(params.get("max_tokens", 256))
    dev = torch.device(config.DEVICE)
    from .engine import ModelManager
    model, tok = ModelManager.get(model_id)
    model.to(dev)
    cfg_max = config_max_len(model.config)

    rows = []
    for item in _suite_items(params):
        try:
            ids = _item_ids(tok, item, dev, max_tokens)
            N = ids.shape[1]
            if N < 24:
                raise ValueError(f"too short (N={N})")
            m = max(4, min(m_req, config.MAX_M, cfg_max - N - 4))
            y_greedy, m_eff = generate_ref(model, tok, ids, m)
            ys = ids.clone()
            for _ in range(m):                            # multinomial temp 0.8 (old script)
                lg = model(ys).logits[:, -1].float()
                nxt = torch.multinomial(torch.softmax(lg / 0.8, -1).squeeze(0), 1)
                ys = torch.cat([ys, nxt[None]], 1)
            y_sampled = ys[:, N:N + m]
            gold_text = str(item.get("gold") or "").strip()
            y_gold = None
            if gold_text:
                y_gold = tok(gold_text, return_tensors="pt",
                             add_special_tokens=False).input_ids.to(dev)[:, :m]
            vers = {"greedy": y_greedy, "sampled": y_sampled}
            if y_gold is not None and y_gold.shape[1] >= 2:
                vers["gold"] = y_gold
            imps = {}
            for name in list(vers):
                yv = vers[name].to(dev)
                mm = yv.shape[1]                     # gold continuations can be shorter than m
                try:
                    imps[name] = _oracle_imp(model, ids, yv, mm, min(m_eff, mm))
                except Exception:
                    vers.pop(name, None)
            if "greedy" not in imps or "sampled" not in imps:
                raise ValueError("reference Y passes failed")
            row = {"idx": int(item.get("idx", 0)), "category": item.get("category", ""), "N": N}
            _top = lambda a: np.argsort(-a)[: max(1, int(0.2 * len(a)))]
            names = list(imps)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    r, pv = spearmanr(imps[a], imps[b])
                    j = jaccard(_top(imps[a]), _top(imps[b]))
                    row[f"rho_{a}_{b}"] = round(float(r), 4)
                    row[f"jac_{a}_{b}"] = round(float(j), 4)
            rows.append(row)
        except Exception as e:
            rows.append({"idx": int(item.get("idx", 0)), "category": item.get("category", ""),
                         "error": str(e)[:200]})
    # aggregate (mean rho / jaccard per pair key across items)
    agg: dict = {}
    for r in rows:
        for k in list(r):
            if k.startswith("rho_"):
                jk = "jac_" + k[4:]
                agg.setdefault(k[4:], []).append((r[k], r.get(jk)))
    summary = {}
    for key, vals in agg.items():
        rhos = [v[0] for v in vals if v[0] is not None]
        jacs = [v[1] for v in vals if v[1] is not None]
        summary[key.replace("_", "_vs_", 1)] = {
            "mean_rho": round(float(np.mean(rhos)), 4),
            "mean_jaccard_top20": round(float(np.mean(jacs)), 4),
            "min_rho": round(float(np.min(rhos)), 4), "n": len(rhos)}
    gs = summary.get("greedy_vs_sampled", {}).get("mean_rho")
    verdict = ("stable" if gs is not None and gs > 0.7 else
               "Y-dependent" if gs is not None and gs < 0.4 else "moderate")
    return {"mode": "stability_suite", "model_id": model_id,
            "category": params.get("category", ""), "m_requested": m_req,
            "summary": summary, "verdict": verdict, "rows": rows, "device": config.DEVICE}


@torch.no_grad()
def run_cross_model_suite(params: dict) -> dict:
    """Port of cross_model_check.py: same suite prompts (same token ids required) run
    through two models sequentially; Spearman + Jaccard(top-20%) of canonical oracle
   -importance rankings per item."""
    from scipy.stats import spearmanr
    a = params.get("model_a") or config.DEFAULT_MODEL
    b = params.get("model_b") or "google/gemma-3-4b-it"
    max_tokens = min(int(params.get("max_tokens", 512)), 1024)
    m_req = int(params.get("m", 16))
    raw = bool(params.get("raw_text", False))
    items = _suite_items(params)

    def pass_once(mid):
        from .engine import ModelManager
        dev = torch.device(config.DEVICE)
        model, tok = ModelManager.get(mid)
        model.to(dev)
        cfg_max = config_max_len(model.config)
        out = []
        for item in items:
            try:
                ids = _item_ids(tok, item, dev, max_tokens, raw=raw)
                N = ids.shape[1]
                if N < 24:
                    raise ValueError(f"too short (N={N})")
                m = max(4, min(m_req, config.MAX_M, cfg_max - N - 4))
                y, m_eff = generate_ref(model, tok, ids, m)
                imp = _oracle_imp(model, ids, y, m, m_eff)
                out.append({"idx": int(item.get("idx", 0)), "N": N,
                            "ids_hash": int(hash(ids[0].detach().cpu().numpy().tobytes()) & 0x7fffffff),
                            "imp": imp})
            except Exception as e:
                out.append({"idx": int(item.get("idx", 0)), "error": str(e)[:200]})
        del model
        torch.cuda.empty_cache()
        return out, tok

    res_a, tok_a = pass_once(a)
    res_b, tok_b = pass_once(b)
    vocab_match = (len(tok_a) == len(tok_b))
    rows, rhos, jacs = [], [], []
    _top = lambda v: np.argsort(-np.asarray(v))[: max(1, int(0.2 * len(v)))]
    for ra, rb in zip(res_a, res_b):
        row = {"idx": ra["idx"]}
        if "error" in ra or "error" in rb:
            row["error"] = ra.get("error") or rb.get("error")
        elif ra["N"] != rb["N"] or ra["ids_hash"] != rb["ids_hash"]:
            row["error"] = "tokenization differs between models (skipped)"
        else:
            n = min(len(ra["imp"]), len(rb["imp"]))
            r, pv = spearmanr(ra["imp"][:n], rb["imp"][:n])
            j = jaccard(_top(ra["imp"]), _top(rb["imp"]))
            row.update({"N": ra["N"], "rho": round(float(r), 4), "p": round(float(pv), 5),
                        "jaccard_top20": round(float(j), 4)})
            rhos.append(float(r)); jacs.append(float(j))
        rows.append(row)
    summary = None
    if rhos:
        summary = {"mean_rho": round(float(np.mean(rhos)), 4),
                   "mean_jaccard_top20": round(float(np.mean(jacs)), 4),
                   "min_rho": round(float(np.min(rhos)), 4),
                   "max_rho": round(float(np.max(rhos)), 4), "n": len(rhos)}
    verdict = ("not comparable (different tokenizers)" if not vocab_match else
               "consistent" if summary and summary["mean_rho"] > 0.6 else
               "partially consistent" if summary and summary["mean_rho"] > 0.3 else
               "no comparable items (tokenization mismatch)" if not rhos else
               "divergent")
    return {"mode": "cross_model_suite", "model_a": a, "model_b": b,
            "tokenization": "raw_text" if raw else "chat_template",
            "category": params.get("category", ""), "tokenizer_vocab_match": vocab_match,
            "summary": summary, "verdict": verdict, "rows": rows,
            "device": config.DEVICE}
