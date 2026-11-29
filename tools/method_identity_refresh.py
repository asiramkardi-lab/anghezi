#!/usr/bin/env python
"""Identity audit re-run on the PARITY-FIXED refresh (round-9, 26 Nov).

Question from the reviewer: does fastgen's score-proportionality to h2o lower the
count of independently-behaving methods in the refreshed matrix?

From the refreshed raw matrix (no GPU):
  1. exact duplicate groups (same rule as method_identity_audit.py: identical on
     ALL per-item metrics -> same global mask);
  2. additionally, PERFECT behavioral co-movement pairs: Spearman between the two
     methods' per-item metric vectors == 1 (rank-identical behaviour on every
     item), which score-proportional methods must satisfy even when keeps differ.
Writes results/method_identity_refresh.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("FUTUREKL_MRAW") or ROOT / "results" / "experiments_matrixrefresh" / "matrix" / "raw")
METRICS = ("spearman", "delta_nll", "jaccard")


def per_item_vectors(d: dict, methods: list[str]) -> dict[str, dict[str, dict[int, float]]]:
    items = [it for it in d["items"] if it.get("methods")]
    vec: dict[str, dict[str, dict[int, float]]] = {m: {k: {} for k in METRICS} for m in methods}
    for it in items:
        for m in methods:
            row = it["methods"].get(m, {})
            for k in METRICS:
                v = row.get(k)
                if isinstance(v, (int, float)):
                    vec[m][k][it["idx"]] = float(v)
    return vec


def main() -> int:
    agg = json.loads((RAW.parent / "result.json").read_text(encoding="utf-8"))["result"]["per_model"]
    out: dict = {"source": str(RAW.relative_to(ROOT)),
                 "models": {},
                 "note": "co-movement = per-item Spearman == 1 on all shared metrics; "
                         "score-proportional methods (6.15 note پ) must show it even with different keeps"}
    for f in sorted(RAW.glob("matrix__*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        model = d["model_id"]
        methods = [mm["method"] for mm in d["methods"]]
        vec = per_item_vectors(d, methods)
        # 1. exact duplicate groups (same rule as the stored audit)
        key = {m: tuple(round(vec[m][k][i], 12) for k in METRICS for i in sorted(vec[m][k]))
               for m in methods}
        groups: list[list[str]] = []
        for m in methods:
            hit = next((g for g in groups if key[m] == key[g[0]]), None)
            if hit:
                hit.append(m)
            else:
                groups.append([m])
        groups = [g for g in groups if len(g) > 1]
        # 2. perfect co-movement pairs on the spearman vector (rho per item)
        co: list[dict] = []
        ms = [m for m in methods if vec[m]["spearman"]]
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                shared = sorted(set(vec[a]["spearman"]) & set(vec[b]["spearman"]))
                if len(shared) < 4:
                    continue
                va = np.asarray([vec[a]["spearman"][j] for j in shared])
                vb = np.asarray([vec[b]["spearman"][j] for j in shared])
                if spearmanr(va, vb).statistic >= 0.9999:
                    sd = sorted(set(vec[a]["delta_nll"]) & set(vec[b]["delta_nll"]))
                    same_dn = bool(sd) and all(
                        abs(vec[a]["delta_nll"][j] - vec[b]["delta_nll"][j]) < 1e-9 for j in sd)
                    co.append({"a": a, "b": b, "same_dnll_items": same_dn, "n_items": len(shared)})
        o = {"n_all": len(methods),
             "effective_independent_methods": agg[model]["effective_independent_methods"],
             "exact_duplicate_groups": groups,
             "perfect_comovement_pairs_on_rho": co}
        out["models"][model] = o
        print(f"{model.split('/')[-1]}: dup groups {groups}; co-movement pairs "
              f"{[(c['a'], c['b'], c['same_dnll_items']) for c in co]}")
    dst = Path(os.environ.get("FUTUREKL_IDREF_OUT") or ROOT / "results" / "method_identity_refresh.json")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
