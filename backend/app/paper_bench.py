"""Paper benchmark: official published eviction methods vs the CANONICAL Idea-6 oracle.

Every registered kv method (H2O -- Zhang et al. NeurIPS'23, github.com/FMInference/H2O;
PyramidKV -- Cai et al. ICLR'24, github.com/IsaacRe/PyramidKV; RocketKV --
github.com/NVlabs/RocketKV; SnapKV, AdaKV, Quest, SparQ, KVzip, DuoAttention, ...
see app/kv_methods/*, each carrying an OFFICIAL ALGORITHM docstring) already scores
tokens from real attention.  This module measures, per suite item:

  1. the CANONICAL oracle importance  imp(t_i) = SUM_k KL(p_k || q_{i,k})  via
     physical single-token removal (oracle.run_remove -- one forward per token);
  2. every official method's OWN per-token importance on the same real per-layer
     attention + post-RoPE Q/K (kv_bridge.score_kv_methods, one hooked forward),
     together with the method's TRUE dNLL at the shared budget;

and reports for each paper method the agreement with the canonical oracle
(per-item Spearman/Kendall/recall@k, sinks excluded -- exactly the learned-ladder
yardstick from learned._rank_metrics) plus mean delta-NLL.

Low rank-agreement (e.g. H2O's cumulative received attention) under the canonical
definition is itself a finding: published importance heuristics were designed for
causal next-token loss, not for future-window KL under physical removal.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Dict, List

import numpy as np
import torch

from . import config
from . import kv_bridge
from . import suite_store
from .learned import _agg, _rank_metrics
from .oracle import (config_max_len, generate_ref, k_budget, make_units, run_evict, run_neutral, run_remove,
                     run_zero, truncate_ids)
from .runner import ModelManager

_log = logging.getLogger(__name__)


def _suite_prompts(n_items: int, seed: int, category: str = "") -> List[dict]:
    items = []
    with open(suite_store.SUITE_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                it = json.loads(line)
                if category and it.get("category", "") != category:
                    continue
                items.append(it)
    if not items:
        raise ValueError(
            f"suite file empty/missing or no items for category={category!r}: "
            f"{suite_store.SUITE_PATH}")
    rng = np.random.RandomState(seed)
    idxs = rng.choice(len(items), size=min(n_items, len(items)), replace=False)
    out = []
    for i in idxs:
        it = items[int(i)]
        out.append({"category": it.get("category", ""), "idx": int(it.get("idx", i)),
                    "text": it["messages"][-1]["content"]})
    return out


def run_paper_bench(params: dict) -> dict:
    """Job fn: canonical oracle labels vs every official paper method, per suite item."""
    model_id = params.get("model_id") or config.DEFAULT_MODEL
    n_items = int(params.get("n_items", 10))
    m_req = int(params.get("m", 24))
    max_tokens = int(params.get("max_tokens", 384))
    seed = int(params.get("seed", 11))
    frac = float(params.get("frac", config.DEFAULT_FRAC))
    max_layers = params.get("max_layers")
    category = str(params.get("category", "") or "")
    # [v2] labelling intervention / divergence are now parameters (defaults = original behaviour)
    scheme = str(params.get("scheme", "remove"))
    metric = str(params.get("metric", "kl"))
    if scheme not in ("remove", "evict", "zero", "neutral"):
        raise ValueError(f"paper_bench scheme must be remove|evict|zero|neutral, got {scheme!r}")
    label_fn = {"remove": run_remove, "evict": run_evict, "zero": run_zero, "neutral": run_neutral}[scheme]

    model, tok = ModelManager.get(model_id)
    dev = torch.device(config.DEVICE)
    prompts = _suite_prompts(n_items, seed, category)
    names = kv_bridge.all_method_names()
    cfg_max = config_max_len(model.config)

    per_name: Dict[str, List[dict]] = {n: [] for n in names}
    per_name_dnll: Dict[str, List[float]] = {n: [] for n in names}
    per_name_jacc: Dict[str, List[float]] = {n: [] for n in names}
    per_item: List[dict] = []
    t0 = time.time()

    for k, pr in enumerate(prompts):
        try:
            prompt_text = tok.apply_chat_template(
                [{"role": "user", "content": pr["text"]}], tokenize=False,
                add_generation_prompt=True) if getattr(tok, "chat_template", None) else pr["text"]
            ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
            ids = truncate_ids(ids, max_tokens, config.TRUNCATE_SIDE).to(dev)   # [v2]
            N = ids.shape[1]
            if N < 24:
                raise ValueError(f"prompt too short after tokenizing (N={N})")
            m = max(4, min(m_req, config.MAX_M, cfg_max - N - 4))

            # 1) canonical teacher labels: physical single-token removal
            y_ref, m_eff = generate_ref(model, tok, ids, m)
            units = make_units(N, 0)[1]
            diffs, _fw = label_fn(model, ids, y_ref, units, m, m_eff,
                                  config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH, metric)
            imp = np.zeros(N, dtype=np.float64)
            for u, (s, e) in enumerate(units):
                imp[s:e] += float(np.asarray(diffs)[u].sum()) / (e - s)

            # oracle kept set at the shared budget (sink forced + top-k by canonical imp)
            K = k_budget(N, frac)
            sink = config.SINK if hasattr(config, "SINK") else 4
            n_rest = max(K - sink, 0)
            rest = np.arange(sink, N)
            oracle_kept = set(sink_keep := list(range(min(sink, N)))) | set(
                rest[np.argsort(-imp[rest])[:n_rest]].tolist())

            # 2) every official method's own scores + true dNLL (one hooked forward)
            block = kv_bridge.score_kv_methods(
                model, ids, y_ref, m, m_eff, names, N, frac,
                sink_tokens=sink, max_layers=max_layers)
            if block.get("error"):
                raise RuntimeError(str(block["error"]))

            rec = {"idx": pr["idx"], "category": pr["category"], "N": int(N),
                   "m": int(m_eff), "methods": {}}
            for row in block["methods"]:
                nm = row["method"]
                imp_m = np.asarray(row["imp"], dtype=np.float64)
                mets = _rank_metrics(imp[:len(imp_m)], imp_m, frac)
                per_name[nm].append(mets)
                per_name_dnll[nm].append(float(row["delta_nll"]))
                kept_m = set(int(i) for i, b in enumerate(row["kept"]) if b)
                j = len(kept_m & oracle_kept) / max(1, len(kept_m | oracle_kept))
                per_name_jacc[nm].append(j)
                rec["methods"][nm] = {"spearman": mets["spearman"],
                                      "delta_nll": round(float(row["delta_nll"]), 5),
                                      "jaccard": round(j, 3)}
            per_item.append(rec)
        except Exception as e:
            _log.exception("paper bench failed for item %s", pr.get("idx"))
            per_item.append({"idx": pr.get("idx"), "category": pr.get("category"),
                             "error": f"{type(e).__name__}: {e}"})
        finally:
            torch.cuda.empty_cache()

    if not any(per_name[n] for n in names):
        raise ValueError("every sample failed; see per-item errors")

    from .kv_methods import get_method
    rows = []
    for nm in names:
        ag = _agg(per_name[nm])
        dn = [v for v in per_name_dnll[nm] if np.isfinite(v)]
        jj = [v for v in per_name_jacc[nm] if v is not None]
        meth = get_method(nm)
        rows.append({"method": nm, "source": meth.source,
                     "spearman": ag["spearman"], "kendall": ag["kendall"],
                     "recall_at_k": ag["recall_at_k"], "n": ag["n"],
                     "delta_nll_mean": round(float(np.mean(dn)), 6) if dn else None,
                     "jaccard_oracle": round(float(np.mean(jj)), 4) if jj else None})
    rows.sort(key=lambda r: float("inf") if r["spearman"] is None else -r["spearman"])

    return {"model_id": model_id, "scheme": scheme + (" (canonical)" if scheme == "remove" else " (ablation)"), "metric": metric,
        "truncate_side": config.TRUNCATE_SIDE, "use_cache_mode": config.USE_CACHE_MODE, "n_items_ok": len(
        [r for r in per_item if "error" not in r]),
        "frac": frac, "m_requested": m_req, "seed": seed, "category": category,
        "methods": rows,
        "items": per_item, "runtime_s": round(time.time() - t0, 1),
        "note": "official published algorithms from app/kv_methods (see each file's "
                "OFFICIAL ALGORITHM docstring); oracle = canonical single-token "
                "removal future-KL"}
