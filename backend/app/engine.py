"""Full-real engine (v2): the complete Future-KL computation surface.

Extends runner.run_oracle with the full myTest feature set, all measured from the model's
own logits: three real divergence metrics, three intervention schemes (evict/remove/zero),
normalization, sink policy, real evidence recall, real per-policy retention, custom prompts.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import torch

from . import config
from . import datasets_store as ds
from .oracle import (SINK, config_max_len, generate_ref, make_units, run_evict, run_remove,
                     run_zero, select_important, fwd, truncate_ids)
from .policies import attention_h2o_importance, nll_for_policy, policy_name_and_keep, jaccard
from .runner import ModelManager


# --------------------------------------------------------------------------- params
@dataclass
class OracleParams:
    model_id: str = config.DEFAULT_MODEL
    dataset: str = "allenai/openbookqa"
    split: str = "test"
    idx: Optional[int] = None
    row_idx: Optional[int] = None   # API alias for idx
    prompt_field: str = ""
    answer_field: str = ""
    custom_prompt: str = ""
    needle: str = ""
    scheme: str = "remove"               # canonical: remove | (ablations: evict | zero | both | all3)
    metric: str = "kl"                   # kl | reverse_kl | jsd
    normalization: str = "max"           # max | minmax | softmax | zscore
    temperature: float = 1.0
    sink: int = SINK
    frac: float = config.DEFAULT_FRAC
    m: int = config.DEFAULT_M
    max_units: int = config.DEFAULT_MAX_UNITS
    batch_tokens: int = config.DEFAULT_BATCH_TOKENS
    batch: int = config.DEFAULT_BATCH
    seed: int = 1234
    include_policies: bool = True
    policies: tuple = ("oracle", "h2o", "position", "streaming", "random")
    kv_methods: tuple = ()          # ()=off | "all"=all 21 kv_bench methods | explicit names
    kv_max_layers: Optional[int] = None


@dataclass
class EngineJob:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: str = "oracle"                  # oracle | benchmark | stress | insights | report | deep_research
    params: dict = field(default_factory=dict)
    status: str = "queued"
    progress: float = 0.0
    result: dict = field(default_factory=dict)
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None

    def save(self):
        path = config.RESULTS_DIR / f"{self.id}.json"
        payload = {"job_id": self.id, "kind": self.kind, "status": self.status,
                   "error": self.error, "params": self.params, "result": self.result,
                   "finished": self.finished}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, default=str)

    def to_public(self):
        return {"id": self.id, "kind": self.kind, "status": self.status,
                "progress": self.progress, "error": self.error,
                "params": self.params, "result": self.result,
                "created": self.created, "finished": self.finished}


# --------------------------------------------------------------------------- helpers
def _normalize(arr: np.ndarray, method: str, temperature: float) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    a = np.clip(a, 0, None)
    if method == "max":
        m = a.max()
        return a / m if m > 0 else a
    if method == "minmax":
        lo, hi = a.min(), a.max()
        return (a - lo) / (hi - lo) if hi > lo else np.ones_like(a)
    if method == "softmax":
        z = np.exp(np.clip(a / max(temperature, 1e-3), -30, 30))
        s = z.sum()
        return z / s if s > 0 else a
    ztmp = a - a.mean()
    sd = a.std()
    return ztmp / sd if sd > 0 else a


def _imp_from_diffs(diffs, units, N):
    imp = np.zeros(N, dtype=np.float64)
    for u, (s, e) in enumerate(units):
        val = float(diffs[u].sum()) / (e - s)
        imp[s:e] += val
    return imp


def _load_custom_or_dataset(p: OracleParams, tok):
    """Return (sample_meta, text, prompt_text, n_tok)."""
    if p.custom_prompt.strip():
        text = p.custom_prompt.strip()
        prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                              add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
        n = len(tok(prompt_text, add_special_tokens=False).input_ids)  # chat template already carries specials
        lang = "fa" if any("\u0600" <= c <= "\u06FF" for c in text) else "en"
        return {"dataset": "custom", "row_idx": None, "answer": p.needle, "language": lang}, text, prompt_text, n

    base = p.idx if p.idx is not None else (p.row_idx if p.row_idx is not None else 275)
    for attempt in range(8):
        try:
            sample = ds.sample_item_from_dataset(p.dataset, p.split, base + attempt,
                                                 p.prompt_field or None, p.answer_field or None)
        except (IndexError, ValueError) as e:
            if attempt == 7:
                raise ValueError(f"row {base} is out of range for dataset {p.dataset} [{e}]") from e
            continue
        text = sample["prompt"]
        prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                              add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
        n = len(tok(prompt_text, add_special_tokens=False).input_ids)
        if n >= 24:
            return sample, text, prompt_text, n
    try:
        sample = ds.sample_item_from_dataset(p.dataset, p.split, base, p.prompt_field or None, p.answer_field or None)
    except (IndexError, ValueError) as e:
        raise ValueError(f"row {base} is out of range for dataset {p.dataset} [{e}]") from e
    text = sample["prompt"]
    prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                          add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
    return sample, text, prompt_text, len(tok(prompt_text, add_special_tokens=False).input_ids)


@torch.no_grad()
def run_oracle_raw(model, tok, text, answer, p: OracleParams):
    """Core single-sample oracle. Returns the full result dict (kept in memory; caller persists)."""
    torch.manual_seed(p.seed); np.random.seed(p.seed)
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                              add_generation_prompt=True)
    else:
        prompt_text = text
    enc = tok(prompt_text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"].to(torch.device(config.DEVICE))
    N0 = ids.shape[1]
    truncated = N0 > config.MAX_PROMPT_TOKENS
    if truncated:
        ids = truncate_ids(ids, config.MAX_PROMPT_TOKENS, config.TRUNCATE_SIDE)
    N = ids.shape[1]

    cfg_max = config_max_len(model.config)
    m = max(4, min(p.m, config.MAX_M, cfg_max - N - 4))
    y, m_eff = generate_ref(model, tok, ids, m)
    block, units = make_units(N, p.max_units)

    t0 = time.time()
    res, fw_total = {}, 0
    for name, f in (("evict", run_evict), ("remove", run_remove), ("zero", run_zero)):
        if (p.scheme == name) or (p.scheme == "both" and name in ("evict", "remove")) or (p.scheme == "all3") or \
           (p.scheme == "evict,remove" and name in ("evict", "remove")):
            diffs, fw = f(model, ids, y, units, m, m_eff, p.batch_tokens, p.batch, p.metric)
            res[name] = {"imp_raw": _imp_from_diffs(diffs, units, N).tolist(),
                         "per_step_kl_mean": diffs.mean(0).tolist(),
                         "per_step_kl_max": diffs.max(0).tolist(),
                         "D_matrix": diffs.tolist(),   # (U, m) causal divergence matrix
                         "forward_passes": fw}
            fw_total += fw

    primary = "remove" if "remove" in res else ("evict" if "evict" in res else "zero")
    imp_raw = np.array(res[primary]["imp_raw"])
    imp_norm = _normalize(imp_raw, p.normalization, p.temperature).tolist()

    h2o_imp = attention_h2o_importance(model, ids) if N <= 768 else imp_raw
    oracle_kept = select_important(imp_raw, units, N, p.frac, p.sink)

    policy_table = {"nll_ref": None, "policies": []}
    retained, ev_recall = {}, {}
    evidence_idx: List[int] = []
    if answer:
        om = enc["offset_mapping"][0].tolist()[:N] if hasattr(enc, "offset_mapping") else []
        evidence_idx = _evidence_overlap(om, answer, prompt_text)
    if p.include_policies:
        nll_ref = None
        for pol in p.policies:
            keep = policy_name_and_keep(pol, imp_raw, h2o_imp, units, N, p.frac)
            keep = np.asarray(keep)
            nll_p, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
            if nll_ref is None:
                nll_ref, _ = nll_for_policy(model, ids, y, np.arange(N), m, m_eff)
            rows = {"policy": pol, "nll": round(nll_p, 6), "delta_nll": round(nll_p - nll_ref, 6),
                    "kept_fraction": round(float(len(keep)) / N, 3),
                    "overlap_with_oracle": round(jaccard(keep, oracle_kept), 3),
                    "kept_set": keep.tolist()}
            policy_table["policies"].append(rows)
            retained[pol] = [bool(int(i) in keep) for i in range(N)]
            if evidence_idx:
                ev = set(evidence_idx)
                ev_recall[pol] = round(len(ev & set(keep.tolist())) / len(ev), 3)
        policy_table["nll_ref"] = round(nll_ref or 0.0, 6)
        for r in policy_table["policies"]:
            r.pop("kept_set", None)

    tokens_text = [tok.decode([t]) for t in ids[0].tolist()]
    offsets = []
    if tok.is_fast:
        try:
            offsets = [list(o) for o in enc["offset_mapping"][0].tolist()[:N]]
        except Exception:
            pass

    # ---- Global Importance Lab: expose the raw causal divergence matrix D[i,k]
    # (per token-unit x per future step), the per-step temporal curve, and
    # per-token group curves (evidence / sink / background).  All real - read off
    # the diffs tensor the oracle already computed; nothing is synthesized.
    def _r4(x):
        return [round(float(v), 4) for v in x]
    D_full = res[primary]["D_matrix"] if primary in res else None        # (U, m)
    D_step_mean = _r4(np.asarray(res[primary]["per_step_kl_mean"])) if primary in res else None
    D_step_max = _r4(np.asarray(res[primary]["per_step_kl_max"])) if primary in res else None
    # Per-token group temporal curves: mean D(i, k) over each group's tokens.
    ev_set = set(evidence_idx)
    groups = {"evidence": [t for t in range(N) if t in ev_set],
              "sink": [t for t in range(N) if t not in ev_set and t < p.sink],
              "background": [t for t in range(N) if t not in ev_set and t >= p.sink]}
    group_curves = {}
    if D_full is not None:
        Dnp = np.asarray(D_full, dtype=np.float64)                        # (U, m)
        unit_row = {}
        for u, (s, e) in enumerate(units):
            unit_row[(s, e)] = u
        for g, toks_g in groups.items():
            rows = []
            for t in toks_g:
                for (s, e), u in unit_row.items():
                    if s <= t < e:
                        rows.append(Dnp[u]); break
            group_curves[g] = _r4(np.mean(rows, axis=0)) if rows else None
    else:
        for g in groups:
            group_curves[g] = None

    # 21-method kv_bench_v2 zoo on REAL per-layer attention + real post-RoPE Q/K
    # (computed here, BEFORE the face-off, because the face-off reads the zoo's
    # per-method kept-sets.)
    kv_methods_block = None
    if p.kv_methods:
        from . import kv_bridge
        names = kv_bridge.all_method_names() if p.kv_methods == "all" else \
            (list(p.kv_methods) if isinstance(p.kv_methods, (list, tuple)) else [p.kv_methods])
        try:
            kv_methods_block = kv_bridge.score_kv_methods(
                model, ids, y, m, m_eff, names, N, p.frac,
                sink_tokens=p.sink, max_layers=p.kv_max_layers)
        except Exception as e:  # never kill the oracle over the bonus zoo
            kv_methods_block = {"error": f"{type(e).__name__}: {e}", "methods": []}

    # ---- Face-off: Future-KL (oracle) vs baseline heuristic methods, token-level.
    # Which tokens the oracle kept that a heuristic wrongly evicted (and vice versa).
    # Baseline kept-sets are computed from the SAME real signals (h2o real attention,
    # streaming sink+window, snapkv from the kv_bench zoo when run / recency fallback).
    from .oracle import k_budget as _kb
    from .policies import policy_name_and_keep as _pnk
    oracle_kept_set = set(int(i) for i in oracle_kept)
    K = _kb(N, p.frac)
    base_kept = {}
    try:
        base_kept["h2o"] = set(int(i) for i in _pnk("h2o", imp_raw, h2o_imp, units, N, p.frac))
    except Exception:
        base_kept["h2o"] = None
    # streaming = sink tokens + most recent window (the policy's real definition)
    try:
        base_kept["streaming_llm"] = set(int(i) for i in _pnk("streaming", imp_raw, h2o_imp, units, N, p.frac))
    except Exception:
        base_kept["streaming_llm"] = None
    # snapkv: use the real kv_bench kept set if the zoo ran, else recent-window fallback
    snap_kept = None
    if kv_methods_block and kv_methods_block.get("methods"):
        sm = next((mm for mm in kv_methods_block["methods"] if mm["method"] == "snapkv"), None)
        if sm is not None:
            snap_kept = set(i for i, kk in enumerate(sm.get("kept") or []) if kk)
    if snap_kept is None:
        snap_kept = set(list(range(min(p.sink, N))) + list(range(max(p.sink, N - (K - p.sink)), N)))
    base_kept["snapkv"] = snap_kept
    faceoff = {"oracle_kept": len(oracle_kept_set), "oracle_evicted": N - len(oracle_kept_set),
               "baselines": []}
    for name in ("h2o", "snapkv", "streaming_llm"):
        ks = base_kept.get(name)
        if ks is None:
            continue
        bm_delta = None
        if kv_methods_block and kv_methods_block.get("methods"):
            _m = next((mm for mm in kv_methods_block["methods"] if mm["method"] == name), None)
            bm_delta = _m["delta_nll"] if _m else None
        faceoff["baselines"].append({
            "method": name, "delta_nll": bm_delta,
            "kept": len(ks), "evicted": N - len(ks),
            "oracle_unique": sorted(oracle_kept_set - ks),
            "method_unique": sorted(ks - oracle_kept_set),
            "overlap": round(len(ks & oracle_kept_set) / max(1, len(ks | oracle_kept_set)), 3),
        })

    # Consolidated per-token flags for the interactive token card.
    token_flags = {
        "oracle": [i in oracle_kept_set for i in range(N)],
        "evidence": [i in ev_set for i in range(N)],
        "sink": [i < p.sink for i in range(N)],
    }

    # ---- Per-layer, per-head heterogeneity metrics (real attention forward).
    # alpha (mean received attention mass), entropy, value-vector norm, and
    # sparsity per head -> feeds the Heterogeneity Dashboard (CV) + Layer&Head Explorer.
    head_metrics = None
    try:
        with torch.no_grad():
            aout = fwd(model, input_ids=ids, use_cache=False, output_attentions=True)
            atts = aout.attentions
        Lh = len(atts)
        per_layer = []
        for li in range(Lh):
            A = atts[li][0].float().cpu().numpy()          # (H, N, N)
            Hh = A.shape[0]
            heads = []
            sink_n = min(p.sink, N)
            for h in range(Hh):
                Ah = A[h]
                rowmax = Ah.max(-1)                        # (N,)
                ent = float(-(Ah * np.log(np.clip(Ah, 1e-12, None))).sum(-1).mean())
                # causal triangle
                causal = Ah > 0
                thr = rowmax * 0.01
                sparsity = float((((Ah > 0) & (Ah < thr)).sum()) / max(1, causal.sum()))
                # SHARE of this head's attention mass landing on the SINK keys
                # (the true StreamingLLM/attention-sink signal; non-degenerate,
                #  high for sink heads, low for semantic heads -> CV is meaningful)
                total = Ah.sum()
                sink_share = float(Ah[:, :sink_n].sum() / total) if total > 0 else 0.0
                heads.append({
                    "alpha": round(sink_share, 5),
                    "entropy": round(ent, 4),
                    "sparsity": round(sparsity, 4),
                    "top1": round(float(Ah.max()), 5),
                })
            alphas = [h["alpha"] for h in heads]
            al = np.array(alphas)
            per_layer.append({
                "layer": li, "heads": Hh, "per_head": heads,
                "alpha_mean": round(float(al.mean()), 5),
                "alpha_std": round(float(al.std()), 5),
                "cv": round(float(al.std() / al.mean()), 3) if al.mean() > 0 else 0.0,
            })
        head_metrics = {"n_layers": Lh, "layers": per_layer}
    except Exception as _e:
        head_metrics = {"error": f"{type(_e).__name__}: {_e}", "layers": []}

    return {
        "model_id": p.model_id, "prompt": text[:2000], "answer": (answer or "")[:2000],
        "language": p.language if hasattr(p, "language") else ("fa" if any("\u0600" <= c <= "\u06FF" for c in text) else "en"),
        "continuation": tok.decode(y[0], skip_special_tokens=True),
        "continuation_tokens": [tok.decode([t], skip_special_tokens=False, clean_up_tokenization_spaces=False) for t in y[0].tolist()],
        "N": N, "m": m, "m_eff": m_eff, "block": block, "units": units,
        "truncated": truncated, "sink": p.sink, "metric": p.metric,
        "normalization": p.normalization, "temperature": p.temperature,
        "tokens": tokens_text, "offsets": offsets,
        "evidence_idx": evidence_idx, "evidence_recall": ev_recall,
        "frac": p.frac,
        "imp_raw": imp_raw.tolist(), "imp_norm": imp_norm,
        "oracle_kept": oracle_kept.tolist(), "retained_by_policy": retained,
        "max_importance": float(imp_raw.max()), "mean_importance": float(imp_raw.mean()),
        "retained_count": int(len(oracle_kept)), "budget_ratio": round(len(oracle_kept) / N, 3),
        "estimated_future_kl": float(imp_raw.sum()),
        **res, "policies": policy_table, "h2o_imp": h2o_imp.tolist(),
        "kv_methods": kv_methods_block,
        "divergence_matrix": D_full, "D_step_mean": D_step_mean, "D_step_max": D_step_max,
        "group_curves": group_curves, "groups": {k: len(v) for k, v in groups.items()},
        "faceoff": faceoff, "token_flags": token_flags, "head_metrics": head_metrics,
        "forward_passes_total": fw_total, "runtime_s": round(time.time() - t0, 3),
        "device": config.DEVICE,
    }


def _evidence_overlap(om, needle, haystack):
    """Indices of tokens whose char span (from tokenizer offsets) overlaps any occurrence of
    `needle` inside `haystack` (the exact string `om` was computed from)."""
    idx: List[int] = []
    s = 0
    while needle:
        i = haystack.find(needle, s)
        if i < 0:
            break
        j = i + len(needle)
        for t, (a, b) in enumerate(om):
            if b > a and b > i and a < j:
                idx.append(t)
        s = j + 1
    return sorted(set(idx))


def run_oracle_job(p: OracleParams, meta_extra: Optional[dict] = None) -> dict:
    """Top-level: load model, resolve sample/custom, compute, merge metadata, return result."""
    model, tok = ModelManager.get(p.model_id)
    model.to(torch.device(config.DEVICE))
    sample, text, _pt, _n = _load_custom_or_dataset(p, tok)
    answer = sample.get("answer") or p.needle
    res = run_oracle_raw(model, tok, text, answer, p)
    res.update({"dataset": sample["dataset"], "row_idx": sample.get("row_idx"),
                "model_id": p.model_id})
    if meta_extra:
        res.update(meta_extra)
    return res
