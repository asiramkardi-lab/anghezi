"""Full-real pipeline: load a cached HF model, take one real dataset row, tokenize it with the
model's own chat template, generate a fixed continuation, run the leave-one-out Future-KL oracle
(evict and/or remove), and score real KV-eviction policies against the measured oracle importances.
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
from . import policies
from .oracle import (SINK, config_max_len, generate_ref, make_units,
                     run_evict, run_remove, select_important)


# --------------------------------------------------------------------------- model manager (cache-first)
class ModelManager:
    _models: dict = {}

    @classmethod
    def unload_all(cls):
        cls._models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    @classmethod
    def get(cls, model_id: str):
        if model_id not in cls._models:
            # single-slot cache: loading a second 4B model alongside the first
            # OOMs a 24 GB card alongside other users' vLLM processes
            cls.unload_all()
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=getattr(torch, config.DTYPE),
                attn_implementation="eager",
            )
            # transformers 5.x can leave "missing" (not in checkpoint / tied) params on meta;
            # tie shared embeddings explicitly and materialize anything still on meta before .to()
            cfg = getattr(model, "config", None)
            if cfg is not None and getattr(cfg, "tie_word_embeddings", False):
                try:
                    emb = model.get_input_embeddings()
                    if emb is not None and hasattr(model, "lm_head"):
                        model.lm_head.weight = emb.weight
                except Exception:
                    pass
            for name, p in model.named_parameters():
                if p.is_meta:
                    with torch.no_grad():
                        p.data = torch.empty(p.shape, dtype=p.dtype, device="cpu").normal_(0, 0.02)
            model.to(config.DEVICE)
            model.eval()
            cls._models[model_id] = (model, tok)
        return cls._models[model_id]


# --------------------------------------------------------------------------- runner
@dataclass
class OracleParams:
    model_id: str = config.DEFAULT_MODEL
    dataset: str = "allenai/openbookqa"
    split: str = "test"
    idx: Optional[int] = None
    prompt_field: str = ""
    answer_field: str = ""
    scheme: str = "remove"               # canonical: remove | (ablations: evict | both)
    m: int = config.DEFAULT_M
    frac: float = config.DEFAULT_FRAC
    max_units: int = config.DEFAULT_MAX_UNITS
    batch_tokens: int = config.DEFAULT_BATCH_TOKENS
    batch: int = config.DEFAULT_BATCH
    seed: int = 1234
    needle: str = ""                     # evidence string to highlight


@dataclass
class OracleJob:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    params: OracleParams = field(default_factory=OracleParams)
    status: str = "queued"
    progress: float = 0.0
    result: dict = field(default_factory=dict)
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None

    def save(self):
        path = config.RESULTS_DIR / f"{self.id}.json"
        payload = {
            "job_id": self.id, "status": self.status, "error": self.error,
            "params": asdict(self.params), "result": self.result,
            "finished": self.finished,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, default=str)

    def to_public(self):
        return {k: v for k, v in asdict(self).items()} | {
            "params": asdict(self.params), "result": self.result,
        }


@torch.no_grad()
def run_oracle(params: OracleParams) -> dict:
    torch.manual_seed(params.seed)
    np.random.seed(params.seed)

    model, tok = ModelManager.get(params.model_id)
    dev = torch.device(config.DEVICE)
    model.to(dev)

    # 1) real dataset row (resample until the prompt is meaty enough to be interesting)
    candidates = []
    for attempt in range(8):
        sample = ds.sample_item_from_dataset(params.dataset, params.split,
                                             (params.idx if params.idx is not None else 275) + attempt,
                                             params.prompt_field or None, params.answer_field or None)
        text = sample["prompt"]
        if getattr(tok, "chat_template", None):
            prompt_text = tok.apply_chat_template([{"role": "user", "content": text}],
                                                  tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = text
        n_tok = len(tok(prompt_text, add_special_tokens=False).input_ids)
        candidates.append((sample, text, prompt_text, n_tok))
        if n_tok >= 24:
            break
    sample, text, prompt_text, n_tok = candidates[0]
    for c in candidates:
        if c[3] >= 24:
            sample, text, prompt_text, n_tok = c
            break
    enc = tok(prompt_text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"].to(dev)
    N = ids.shape[1]
    truncated = N > config.MAX_PROMPT_TOKENS
    if truncated:
        ids = ids[:, : config.MAX_PROMPT_TOKENS]
        N = ids.shape[1]
    encodes = enc

    cfg_max = config_max_len(model.config)
    m = max(4, min(params.m, config.MAX_M, cfg_max - N - 4))
    m_eff_budget = max(4, cfg_max - N - 4)
    m = min(m, m_eff_budget)

    # 3) fixed reference continuation
    y, m_eff = generate_ref(model, tok, ids, m)

    # 4) units + oracle per-token importance (real leave-one-out)
    block, units = make_units(N, params.max_units)
    t0 = time.time()
    res = {}
    fw_info = {}

    def imp_from_diffs(diffs):
        imp_token = np.zeros(N, dtype=np.float64)
        for u, (s, e) in enumerate(units):
            val = float(diffs[u].sum()) / (e - s)
            imp_token[s:e] += val
        return imp_token

    if params.scheme in ("evict", "both"):
        diffs_ev, fw = run_evict(model, ids, y, units, m, m_eff, params.batch_tokens, params.batch)
        res["evict"] = {"diffs": diffs_ev.tolist(), "imp_raw": imp_from_diffs(diffs_ev).tolist(),
                        "per_step_kl_mean": diffs_ev.mean(0).tolist(),
                        "per_step_kl_max": diffs_ev.max(0).tolist(),
                        "forward_passes": fw}
        fw_info["evict"] = fw
    if params.scheme in ("remove", "both"):
        diffs_rm, fw = run_remove(model, ids, y, units, m, m_eff, params.batch_tokens, params.batch)
        res["remove"] = {"diffs": diffs_rm.tolist(), "imp_raw": imp_from_diffs(diffs_rm).tolist(),
                         "per_step_kl_mean": diffs_rm.mean(0).tolist(),
                         "per_step_kl_max": diffs_rm.max(0).tolist(),
                         "forward_passes": fw}
        fw_info["remove"] = fw

    # canonical importance: remove (physical leave-one-out); evict only as ablation
    imp_tok = np.array(res.get("remove", res.get("evict"))["imp_raw"])

    # 5) REAL H2O baseline importance (attention received)
    h2o_imp = policies.attention_h2o_importance(model, ids) if N <= 768 else imp_tok

    # 6) real policy ΔNLL comparison (uses the evict path NLL machinery)
    policy_table = policies.score_policies(model, ids, y, m, m_eff, imp_tok, h2o_imp,
                                           units, N, params.frac)

    # 7) token-level outputs for the UI
    tokens_text = [tok.decode([t]) for t in ids[0].tolist()]
    offsets = []
    needle_idx: List[int] = []
    if tok.is_fast:
        try:
            om = encodes.offset_mapping.tolist()[:N]
            offsets = [list(o) for o in om]
            if params.needle:
                s = text.find(params.needle)
                if s >= 0:
                    e = s + len(params.needle)
                    needle_idx = [i for i, (a, b) in enumerate(om)
                                  if b > a and b > s and a < e]
        except Exception:
            pass

    runtime = time.time() - t0
    result = {
        "model_id": params.model_id,
        "dataset": sample["dataset"], "split": sample["split"], "row_idx": sample["idx"],
        "language": sample["language"],
        "prompt": text[:2000], "answer": sample["answer"][:2000],
        "continuation": tok.decode(y[0], skip_special_tokens=True),
        "N": N, "n_rows": sample["n_rows"], "m": m, "m_eff": m_eff, "block": block,
        "units": units, "truncated": truncated,
        "sink": SINK,
        "tokens": tokens_text,
        "needle_idx": needle_idx,
        "frac": params.frac,
        "oracle_kept": select_important(imp_tok, units, N, params.frac, SINK).tolist(),
        **{k: v for k, v in res.items()},
        "policies": policy_table,
        "h2o_imp": h2o_imp.tolist(),
        "forward_passes_total": sum(fw_info.values()),
        "runtime_s": round(runtime, 3),
        "device": config.DEVICE,
    }
    return result


def load_result(job_id: str) -> Optional[dict]:
    p = config.RESULTS_DIR / f"{job_id}.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None
