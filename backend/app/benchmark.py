"""Real benchmark: run the full oracle over N real rows of a dataset and aggregate the true
numbers (mean/max per-horizon KL, per-policy delta-NLL means & spreads, overlaps, evidence
recall). No synthetic values anywhere.
"""
from __future__ import annotations

import statistics
from typing import Dict, List, Optional

import numpy as np

from . import config
from .engine import ModelManager, OracleParams, run_oracle_raw
from . import datasets_store as ds


def _gauss(vals: List[float]):
    if not vals:
        return None, None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 6), round(s, 6), len(vals)


def run_benchmark(params: dict) -> dict:
    p = OracleParams(**{k: v for k, v in params.items() if hasattr(OracleParams, k) and v is not None})
    n = max(1, min(int(params.get("n_samples", 5)), 20))
    model, tok = ModelManager.get(p.model_id)
    model.to(config.DEVICE)

    base = params.get("idx") if params.get("idx") is not None else (params.get("row_idx") if params.get("row_idx") is not None else 275)
    per_horizon = []
    per_policy: Dict[str, List[float]] = {x: [] for x in p.policies}
    overlaps: Dict[str, List[float]] = {x: [] for x in p.policies}
    evidence_recall: Dict[str, List[float]] = {x: [] for x in p.policies}
    samples = []
    total_runtime = 0.0

    row = base
    got = 0
    guard = 0
    while got < n and guard < n * 4:
        guard += 1
        try:
            sample = ds.sample_item_from_dataset(p.dataset, p.split, row,
                                                 params.get("prompt_field") or None,
                                                 params.get("answer_field") or None)
            text = sample["prompt"]
            if len(text) < 16:
                row += 1
                continue
            r = run_oracle_raw(model, tok, text, sample.get("answer") or "", p)
            per_horizon.append(np.array(r["evict"]["per_step_kl_mean"]))
            for pol in p.policies:
                row_pol = next(x for x in r["policies"]["policies"] if x["policy"] == pol)
                per_policy[pol].append(row_pol["delta_nll"])
                overlaps[pol].append(row_pol["overlap_with_oracle"])
                if r["evidence_recall"].get(pol) is not None:
                    evidence_recall[pol].append(r["evidence_recall"][pol])
            samples.append({
                "row_idx": r["row_idx"], "N": r["N"], "m_eff": r["m_eff"],
                "runtime_s": r["runtime_s"],
                "nll_ref": r["policies"]["nll_ref"],
                "policies": {x["policy"]: {"delta_nll": x["delta_nll"],
                                           "overlap": x["overlap_with_oracle"]}
                             for x in r["policies"]["policies"]},
                "imp_mean": r["mean_importance"], "imp_max": r["max_importance"],
                "tokens_n": r["N"],
            })
            total_runtime += r["runtime_s"]
            got += 1
        except Exception as exc:  # OOM/edge rows are skipped, never fabricated
            row += 1
            continue
        row += 1

    max_len = max((len(h) for h in per_horizon), default=0)
    horiz = np.zeros((len(per_horizon), max_len))
    for i, h in enumerate(per_horizon):
        horiz[i, :len(h)] = h
    horizons = ["h" + str(i) for i in range(max_len)]

    policy_agg = []
    for pol in p.policies:
        m, s, c = _gauss(per_policy[pol])
        om, _, _ = _gauss(overlaps[pol])
        er, _, erc = _gauss(evidence_recall[pol])
        policy_agg.append({"policy": pol, "delta_nll_mean": m, "delta_nll_std": s,
                           "n": c, "overlap_oracle_mean": om, "evidence_recall_mean": er,
                           "evidence_recall_n": erc or 0})

    return {
        "model_id": p.model_id, "dataset": p.dataset, "split": p.split,
        "n_samples": got, "requested": n,
        "scheme": p.scheme, "metric": p.metric, "frac": p.frac, "m": p.m,
        "per_horizon_kl_mean": [round(float(x), 6) for x in horiz.mean(0)],
        "per_horizon_kl_max": [round(float(x), 6) for x in horiz.max(0)],
        "horizons": horizons,
        "per_policy_n_raw": per_policy,
        "per_policy_overlap_raw": overlaps,
        "per_policy_evidence_raw": evidence_recall,
        "policy_aggregates": policy_agg,
        "samples": samples,
        "total_runtime_s": round(total_runtime, 3),
        "device": config.DEVICE,
    }
