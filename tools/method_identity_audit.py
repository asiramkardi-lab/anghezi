#!/usr/bin/env python
"""Reviewer item 3 (24 Nov): algorithmic identity of layer/head methods + proxy labels.

The shared harness collapses every per-layer / per-head score into one GLOBAL
keep-set by majority vote, so layer-aware methods can become literally the same
implementation at the mask level (snapkv == pyramidkv in the official run).
Five methods (kivi, kvquant, palu, quest, sparq) never permanently evict and are
measured through a token-eviction proxy; two (duet, specattn) were rewritten
from the paper text because the official repos were unreachable/removed.

This tool, from the stored matrix (no GPU):
  1. groups methods that are EXACT duplicates item-by-item (same global mask);
  2. assigns each method a provenance tier (A official-code port, B paper-text
     rewrite, C no-eviction proxy, D own baseline/proposal);
  3. recomputes the headline judge-vs-damage rank agreement for:
       full list / distinct implementations (one per duplicate group) /
       distinct minus layer-split family / distinct minus proxies,
     so the "25 methods" claim can be reported honestly as "N distinct".
Writes results/method_identity_audit.json.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "experiments_full_20261120" / "matrix" / "raw"
OUT = ROOT / "results" / "method_identity_audit.json"

# Provenance tiers, from the stored source strings + kv_methods docstrings.
TIER = {  # A = ported from official repository; B = rewritten from paper text only;
    # C = official method has NO permanent token eviction (proxy representative);
    # D = our own baseline or proposal (nothing to be equivalent to).
    "adakv": "A", "duo_attention": "A", "fastgen": "A", "foresightkv": "A",
    "h2o": "A", "kvzip": "A", "lukv": "A", "pyramidkv": "A", "rocketkv": "A",
    "snapkv": "A", "kvpop": "B", "rdkv": "B", "duet": "B", "specattn": "B",
    "kivi": "C", "kvquant": "C", "palu": "C", "quest": "C", "sparq": "C",
    "mmr_greedy": "D", "first_k": "D", "full_kv": "D", "last_k": "D",
    "random": "D", "streaming_llm": "D",
}
LAYER_SPLIT = {"adakv", "pyramidkv", "duo_attention", "lukv"}   # budget split over layers/heads
METRICS = ("spearman", "delta_nll", "jaccard")


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def rank_of(vals: dict[str, float], reverse: bool):
    """Ordinal ranks in stored-method order — same convention as group_judge.py,
    so the full_scored variant reproduces the section 6.12 numbers exactly."""
    order = sorted(vals, key=lambda k: vals[k], reverse=reverse)
    return {k: i + 1 for i, k in enumerate(order)}


def rank_agreement(stored_methods: dict, methods: list[str]):
    """Spearman between per-method judge agreement (rho) and damage (-delta_nll).
    Uses the stored means and the same definition as section 6.12, so the
    full_scored variant reproduces those numbers exactly."""
    rho = [stored_methods[m]["spearman"]["mean"] for m in methods]
    dmg = [-stored_methods[m]["delta_nll"]["mean"] for m in methods]
    return spearman(rho, dmg)


def duplicate_groups(items: list[dict], methods: list[str]):
    """Methods identical on ALL per-item metrics are the same global mask."""
    key = {m: tuple(round(it["methods"][m][k], 12) for it in items for k in METRICS
                    if isinstance(it["methods"].get(m, {}).get(k), (int, float))) for m in methods}
    groups: list[list[str]] = []
    for m in methods:
        if any(key[m] == key[g[0]] for g in groups):
            next(g for g in groups if key[g[0]] == key[m]).append(m)
        else:
            groups.append([m])
    return [g for g in groups if len(g) > 1]


def main() -> int:
    stored = json.loads((RAW.parent / "result.json").read_text(encoding="utf-8"))["result"]
    out = {}
    for f in sorted(RAW.glob("matrix__*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        model = d["model_id"]
        items = [it for it in d["items"] if it.get("methods")]
        all_m = [mm["method"] for mm in d["methods"]]
        # method list in stored order, restricted to scored methods (same set as 6.12)
        scored = [m for m in all_m
                  if stored["per_model"][model]["methods"][m].get("spearman")
                  and stored["per_model"][model]["methods"][m]["spearman"].get("mean") is not None
                  and stored["per_model"][model]["methods"][m].get("delta_nll")
                  and stored["per_model"][model]["methods"][m]["delta_nll"].get("mean") is not None]
        dup = duplicate_groups(items, all_m)
        rep = {g[0]: g for g in dup}
        distinct = [m for m in all_m if m not in {x for g in dup for x in g[1:]}]
        distinct_scored = [m for m in distinct if m in scored]
        variants = {
            "full_scored": scored,
            "distinct_scored": distinct_scored,
            "distinct_minus_layer_split": [m for m in distinct_scored if m not in LAYER_SPLIT],
            "distinct_minus_proxies": [m for m in distinct_scored if TIER.get(m) != "C"],
            "distinct_minus_layer_split_and_proxies": [
                m for m in distinct_scored if m not in LAYER_SPLIT and TIER.get(m) != "C"],
        }
        out[model] = {
            "n_all": len(all_m), "n_scored": len(scored),
            "n_distinct": len(distinct), "n_distinct_scored": len(distinct_scored),
            "exact_duplicate_groups": dup,
            "n_effective_stored": None,  # filled from result.json below
            "judge_damage_rank_rho": {k: round(rank_agreement(stored["per_model"][model]["methods"], v), 3)
                                      for k, v in variants.items()},
            "tier_counts": {t: sum(1 for m in distinct if TIER.get(m) == t) for t in "ABCD"},
        }
    for model, o in out.items():
        o["n_effective_stored"] = stored["per_model"][model]["effective_independent_methods"]
    out["_tiers"] = TIER
    out["_layer_split_family"] = sorted(LAYER_SPLIT)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for m, o in out.items():
        if m.startswith("_"):
            continue
        print(f"{m.split('/')[-1]}: all {o['n_all']} -> distinct {o['n_distinct']} "
              f"(dup {o['exact_duplicate_groups']}; stored effective {o['n_effective_stored']})")
        print("  judge/damage rank rho:", json.dumps(o["judge_damage_rank_rho"]))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
