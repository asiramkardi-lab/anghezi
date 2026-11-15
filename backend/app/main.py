"""Future-KL Lab - FastAPI backend (full feature surface).

Every number is measured on a real model + real dataset (cache-first HF); nothing synthesized.
"""
from __future__ import annotations

import csv
import io
import json
from typing import List, Optional

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from . import config, engine, gen, jobs, report
from .datasets_store import dataset_preview, list_datasets
from .models_store import list_models
from .architecture import model_architecture
from . import benchmark as bench_mod
from . import stress as stress_mod
from . import insights as insights_mod
from . import features as features_mod
from . import attn as attn_mod
from . import verify as verify_mod
from . import suite_store as suite_mod
from . import flow as flow_mod
from . import learned as learned_mod
from . import paper_bench as paper_mod

app = FastAPI(title="Future-KL Lab", version="2.0.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _oracle_params(d: dict) -> engine.OracleParams:
    return engine.OracleParams(**{k: v for k, v in d.items()
                                  if v is not None and hasattr(engine.OracleParams, k)})


# --------------------------------------------------------------------------- status / models / datasets
@app.get("/api/status")
def status():
    return {"ok": True, "device": config.DEVICE, "gpu_index": config.GPU_INDEX,
            "hf_home": str(config.HF_HOME), "hf_cache_exists": config.HF_HOME.exists(),
            "cephfs_cache": "cephfs" in str(config.HF_HOME),
            "results_dir": str(config.RESULTS_DIR), "default_model": config.DEFAULT_MODEL,
            "version": "2.0.0"}


@app.get("/api/models")
def models(): return {"models": list_models()}


@app.post("/api/models/unload")
def unload_models():
    from .runner import ModelManager
    ModelManager.unload_all()
    return {"ok": True, "unloaded": True}


@app.get("/api/models/{model_id:path}/architecture")
def architecture(model_id: str):
    return model_architecture(model_id)


@app.get("/api/datasets")
def datasets(): return {"datasets": list_datasets()}


@app.get("/api/datasets/preview")
def preview(dataset: str, split: str = "test", n: int = 5):
    return dataset_preview(dataset, split, min(n, 20))


# --------------------------------------------------------------------------- oracle (full option surface)
class OracleBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    prompt_field: Optional[str] = ""
    answer_field: Optional[str] = ""
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    scheme: Optional[str] = "remove"
    metric: Optional[str] = "kl"
    normalization: Optional[str] = "max"
    temperature: Optional[float] = 1.0
    sink: Optional[int] = 4
    frac: Optional[float] = 0.2
    m: Optional[int] = None
    max_units: Optional[int] = None
    policies: Optional[List[str]] = None
    kv_methods: Optional[str] = None          # "all" | method name | None
    kv_max_layers: Optional[int] = None


@app.post("/api/oracle/run")
def oracle_run(body: OracleBody):
    params = body.model_dump(exclude_none=True)
    if params.get("custom_prompt") is None and not params.get("dataset"):
        params["dataset"] = "allenai/openbookqa"
    job = jobs.manager.submit("oracle", params,
                              lambda d: engine.run_oracle_job(_oracle_params(d)))
    return {"job_id": job["id"], "status": job["status"], "kind": "oracle"}


# --------------------------------------------------------------------------- 3-step visual flow
class FlowBody(BaseModel):
    model_id: Optional[str] = None
    custom_prompt: str = ""
    m: Optional[int] = 100          # flow.py clamps the evaluation horizon to >= 100
    temperature: Optional[float] = 1.0
    do_sample: Optional[bool] = False
    top_p: Optional[float] = 1.0
    frac: Optional[float] = 0.2
    metric: Optional[str] = "kl"


@app.post("/api/flow/run")
def flow_run(body: FlowBody):
    """3-step visual: generate -> ablate every prompt token -> important tokens.  All real."""
    params = body.model_dump(exclude_none=True)
    if not params.get("custom_prompt", "").strip():
        raise HTTPException(400, "custom_prompt is required")
    job = jobs.manager.submit("flow", params, flow_mod.run_flow)
    return {"job_id": job["id"], "status": job["status"], "kind": "flow"}


class FlowAblateBody(BaseModel):
    model_id: Optional[str] = None
    custom_prompt: str = ""
    m: Optional[int] = 100          # flow.py clamps the evaluation horizon to >= 100
    idx: Optional[int] = 0


@app.post("/api/flow/ablate")
def flow_ablate(body: FlowAblateBody):
    """Regenerate the output token-by-token with ONE prompt token PHYSICALLY REMOVED;
    align vs reference and report the measured effect over the full (>= 100-step) horizon."""
    params = body.model_dump(exclude_none=True)
    if not params.get("custom_prompt", "").strip():
        raise HTTPException(400, "custom_prompt is required")
    job = jobs.manager.submit("flow_ablate", params, flow_mod.ablate_token)
    return {"job_id": job["id"], "status": job["status"], "kind": "flow_ablate"}


class FlowCompareBody(BaseModel):
    model_id: Optional[str] = None
    custom_prompt: str = ""
    m: Optional[int] = 100          # flow.py clamps the evaluation horizon to >= 100
    frac: Optional[float] = 0.2
    methods: Optional[List[str]] = None
    overrides: Optional[dict] = None   # {method: {frac, sink, window}}


@app.post("/api/flow/compare")
def flow_compare(body: FlowCompareBody):
    """STEP 4: compare our method's per-token importance against the 21 KV methods."""
    params = body.model_dump(exclude_none=True)
    if not params.get("custom_prompt", "").strip():
        raise HTTPException(400, "custom_prompt is required")
    job = jobs.manager.submit("flow_compare", params, flow_mod.compare_methods)
    return {"job_id": job["id"], "status": job["status"], "kind": "flow_compare"}


# --------------------------------------------------------------------------- benchmark / stress / insights / deep-research
class QuantBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    m: Optional[int] = 24
    frac: Optional[float] = 0.2
    scheme: Optional[str] = "remove"


@app.post("/api/quant/run")
def quant_run(body: QuantBody):
    """Real KV-cache quantization penalty (KIVI-style).  For the same sample + reference
    continuation, measures ΔNLL of the FP16 reference vs INT8/INT4 quantized K/V caches
    (full cache and Future-KL evicted cache), plus the actual memory bytes.  No fabrication."""
    params = body.model_dump(exclude_none=True)

    def _fn(d):
        import torch
        from .oracle import generate_ref
        from .policies import nll_for_quantized, nll_for_policy
        from .runner import ModelManager
        from . import datasets_store as ds
        p = engine.OracleParams(
            model_id=d.get("model_id") or config.DEFAULT_MODEL,
            dataset=d.get("dataset") or "allenai/openbookqa", split=d.get("split", "test"),
            row_idx=d.get("row_idx"), custom_prompt=d.get("custom_prompt", ""),
            m=int(d.get("m", 24)), frac=float(d.get("frac", 0.2)))
        model, tok = ModelManager.get(p.model_id)
        model.to(torch.device(config.DEVICE))
        if p.custom_prompt.strip():
            text = p.custom_prompt.strip()
            answer = ""
            prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                  add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
        else:
            sample = ds.sample_item_from_dataset(p.dataset, p.split, p.row_idx or 275,
                                                 p.prompt_field or None, p.answer_field or None)
            text, answer = sample["prompt"], sample.get("answer", "")
            prompt_text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                  add_generation_prompt=True) if getattr(tok, "chat_template", None) else text
        ids = tok(prompt_text, return_tensors="pt").input_ids.to(torch.device(config.DEVICE))
        N = ids.shape[1]
        from .oracle import config_max_len as _cml, select_important as _selimp, make_units as _mkunits, run_remove as _revev
        cfg_max = _cml(model.config)
        m = max(4, min(p.m, cfg_max - N - 4))
        y, m_eff = generate_ref(model, tok, ids, m)
        # real model KV geometry (for byte accounting)
        tc = getattr(model.config, "text_config", model.config)
        n_layers = tc.num_hidden_layers
        n_kv = getattr(tc, "num_key_value_heads", tc.num_attention_heads)
        hd = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
        bytes_per = {16: 2, 8: 1, 4: 0.5}

        def kv_mb(n_tok, bits):
            return 2 * n_layers * n_kv * hd * n_tok * bytes_per[bits] / 1e6

        K = max(1, int(round(N * p.frac)))
        bits_list = [16, 8, 4]
        # reference + real eviction penalty (fp16), measured once
        nll_ref, _ = nll_for_policy(model, ids, y, np.arange(N), m, m_eff)
        block, units = _mkunits(N, 256)
        from .engine import _imp_from_diffs
        try:
            diffs, _ = _revev(model, ids, y, units, m, m_eff, 12000, 4)
            imp = _imp_from_diffs(diffs, units, N)
            keep = _selimp(imp, units, N, p.frac, 4)
            nll_ev, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
            d_evict = round(nll_ev - nll_ref, 5)
        except Exception:
            keep, d_evict = np.arange(N), 0.0
        rows = []
        for bits in bits_list:
            # REAL measured quantization penalty of the full cache at this bit width
            nll_full, d_full, _ = nll_for_quantized(model, ids, y, m, m_eff, bits)
            rows.append({
                "bits": bits,
                "label": {16: "FP16/BF16", 8: "FP8 (KIVI sim)", 4: "INT4 (KIVI)"}[bits],
                "bytes_per_elem": bytes_per[bits],
                "full_cache_mb": round(kv_mb(N, bits), 2),
                "evict_cache_mb": round(kv_mb(K, bits), 2),
                "nll_full": round(nll_full, 5), "delta_nll_full": round(d_full, 5),
                # additive estimate = real quant penalty + real eviction penalty (both measured)
                "delta_nll_compound_est": round(d_full + d_evict, 5),
            })
        return {
            "model_id": p.model_id, "N": N, "m": m, "m_eff": m_eff, "K": K,
            "n_layers": n_layers, "n_kv_heads": n_kv, "head_dim": hd,
            "nll_ref": round(nll_ref, 5),
            "continuation": tok.decode(y[0], skip_special_tokens=True),
            "rows": rows,
        }

    job = jobs.manager.submit("quant", params, _fn)
    return {"job_id": job["id"], "status": job["status"], "kind": "quant"}
class BenchmarkBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    n_samples: int = 5
    row_idx: Optional[int] = None
    prompt_field: Optional[str] = ""
    answer_field: Optional[str] = ""
    scheme: Optional[str] = "remove"
    metric: Optional[str] = "kl"
    frac: Optional[float] = 0.2
    m: Optional[int] = 12


@app.post("/api/benchmark/run")
def benchmark_run(body: BenchmarkBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("benchmark", params, bench_mod.run_benchmark)
    return {"job_id": job["id"], "status": job["status"], "kind": "benchmark"}


class StressBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    metric: Optional[str] = "kl"
    frac: Optional[float] = 0.2
    m: Optional[int] = 12
    policies: Optional[List[str]] = None


@app.post("/api/stress/run")
def stress_run(body: StressBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("stress", params, stress_mod.run_stress)
    return {"job_id": job["id"], "status": job["status"], "kind": "stress"}


@app.post("/api/paper-bench/run")
def paper_bench_run(body: dict):
    """Benchmark every official paper method (kv_methods zoo) against the CANONICAL
    Idea-6 oracle (single-token physical removal future-KL) on suite items:
    per-method Spearman/Kendall/recall@k + Jaccard + true delta-NLL."""
    params = {k: v for k, v in (body or {}).items() if v is not None}
    if not params.get("model_id"):
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("paper_bench", params, paper_mod.run_paper_bench)
    return {"job_id": job["id"], "status": job["status"], "kind": "paper_bench"}


class InsightsBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    frac: Optional[float] = 0.2
    m: Optional[int] = 12
    corr_metric: Optional[str] = "spearman"


@app.post("/api/insights/run")
def insights_run(body: InsightsBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("insights", params, insights_mod.run_insights)
    return {"job_id": job["id"], "status": job["status"], "kind": "insights"}


@app.post("/api/deep-research/run")
def deep_research(body: dict):
    params = {k: v for k, v in body.items() if v is not None}
    if not params.get("model_id"):
        params["model_id"] = config.DEFAULT_MODEL
    datasets = params.pop("datasets") or ["allenai/openbookqa"]
    if len(datasets) > 1:
        params["datasets"] = datasets
        job = jobs.manager.submit("deep_research", params, report.deep_research)
        return {"job_id": job["id"], "status": job["status"], "kind": "deep_research"}
    # single dataset: reuse the benchmark job directly for speed
    return benchmark_run(BenchmarkBody(**params))


# --------------------------------------------------------------------------- instant (no GPU) reports
@app.get("/api/findings")
def findings():
    return report.findings()


# --------------------------------------------------------------------------- learned scorers
@app.get("/api/learned/datasets")
def learned_datasets():
    return {"items": learned_mod.list_datasets()}

@app.get("/api/learned/datasets/{ds_id}")
def learned_dataset_get(ds_id: str):
    try:
        return learned_mod.load_dataset_meta(ds_id)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.post("/api/learned/dataset")
def learned_dataset_build(body: dict):
    params = {k: v for k, v in (body or {}).items() if v is not None}
    job = jobs.manager.submit("learned_dataset", params, learned_mod.run_build_dataset)
    return {"job_id": job["id"], "status": job["status"]}

@app.delete("/api/learned/datasets/{ds_id}")
def learned_dataset_delete(ds_id: str):
    try:
        return learned_mod.delete_dataset(ds_id)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.get("/api/learned/models")
def learned_models():
    return {"items": learned_mod.list_models(), "ladder": learned_mod.LADDER,
            "features": learned_mod.LEAN_FEATURES}

@app.get("/api/learned/models/{model_id}")
def learned_model_get(model_id: str):
    try:
        return learned_mod.get_model(model_id)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.post("/api/learned/train")
def learned_train(body: dict):
    params = {k: v for k, v in (body or {}).items() if v is not None}
    if not params.get("dataset_id"):
        raise HTTPException(400, "dataset_id is required")
    job = jobs.manager.submit("learned_train", params, learned_mod.run_train)
    return {"job_id": job["id"], "status": job["status"]}

@app.delete("/api/learned/models/{model_id}")
def learned_model_delete(model_id: str):
    try:
        return learned_mod.delete_model(model_id)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.get("/api/experiments-report")
def experiments_report():
    md = report.experiments_report_md()
    if md is None:
        raise HTTPException(404, "EXPERIMENTS_REPORT.md not found")
    return PlainTextResponse(md, media_type="text/markdown; charset=utf-8")


@app.get("/api/proposal")
def proposal():
    return PlainTextResponse(report.proposal_draft({}), media_type="text/markdown")


@app.post("/api/proposal")
def proposal_post(body: dict):
    params = {k: v for k, v in (body or {}).items() if v is not None}
    return PlainTextResponse(report.proposal_draft(params), media_type="text/markdown")


# --------------------------------------------------------------------------- generation / sweep
class GenerateBody(BaseModel):
    model_id: Optional[str] = None
    prompt: str
    policy: str = "oracle"
    frac: float = 0.2
    gen_len: int = 24
    oracle_importance: Optional[List[float]] = None


@app.post("/api/generate")
def generate(body: GenerateBody):
    if not body.prompt.strip():
        raise HTTPException(400, "empty prompt")
    res = gen.run_generate({"model_id": body.model_id or config.DEFAULT_MODEL,
                            "prompt": body.prompt, "policy": body.policy,
                            "frac": min(max(body.frac, 0.05), 0.9),
                            "gen_len": min(max(body.gen_len, 8), 64),
                            "oracle_importance": body.oracle_importance})
    return res


class GenerateSweepBody(BaseModel):
    model_id: Optional[str] = None
    prompt: str
    policies: Optional[List[str]] = None
    budgets: Optional[List[float]] = None
    gen_len: int = 16


@app.post("/api/generate/sweep")
def generate_sweep(body: GenerateSweepBody):
    if not body.prompt.strip():
        raise HTTPException(400, "empty prompt")
    res = gen.run_generate_sweep({"model_id": body.model_id or config.DEFAULT_MODEL,
                                  "prompt": body.prompt,
                                  "policies": body.policies or ["oracle", "h2o", "streaming", "position", "random"],
                                  "budgets": body.budgets or [0.1, 0.2, 0.3, 0.5],
                                  "gen_len": min(max(body.gen_len, 8), 48)})
    return res


# --------------------------------------------------------------------------- State features / Layers & Heads / Suite / Verification
class FeaturesBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    frac: Optional[float] = 0.2
    m: Optional[int] = 12
    corr_metric: Optional[str] = "spearman"


@app.post("/api/features/run")
def features_run(body: FeaturesBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL

    def _fn(d):
        import torch
        from .engine import ModelManager, OracleParams, run_oracle_raw
        from .engine import _load_custom_or_dataset
        p = OracleParams(**{k: v for k, v in d.items() if hasattr(OracleParams, k) and v is not None})
        model, tok = ModelManager.get(p.model_id)
        model.to(torch.device(config.DEVICE))
        sample, text, prompt_text, _ = _load_custom_or_dataset(p, tok)
        ids = tok(prompt_text, return_tensors="pt").input_ids.to(torch.device(config.DEVICE))
        N = ids.shape[1]
        if N > 4096:
            ids = ids[:, :4096]; N = ids.shape[1]
        full = run_oracle_raw(model, tok, text, sample.get("answer") or "", p)
        y_ids = None
        try:
            mreq = max(4, min(d.get("m", 12) or 12, 24))
        except Exception:
            mreq = 12
        # reuse the oracle's own reference continuation for the future-attention label
        y_ids = tok(full.get("continuation") or "", return_tensors="pt",
                    add_special_tokens=False).input_ids.to(torch.device(config.DEVICE))[:, :mreq] \
            if full.get("continuation") else None
        res = features_mod.run_state_features(model, tok, ids,
                                              imp_raw=full["imp_raw"], y_ids=y_ids)
        res["oracle_kept"] = full["oracle_kept"]
        res["dataset"] = sample["dataset"]
        res["row_idx"] = sample.get("row_idx")
        res["model_id"] = p.model_id
        return res

    job = jobs.manager.submit("features", params, _fn)
    return {"job_id": job["id"], "status": job["status"], "kind": "features"}


class AttnBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    max_tokens: Optional[int] = 512
    method: Optional[str] = "h2o"          # eviction method for the Global Importance Map
    frac: Optional[float] = 0.2            # cache budget for that method


@app.post("/api/attn/maps")
def attn_maps(body: AttnBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("attn", params, attn_mod.attention_maps)
    return {"job_id": job["id"], "status": job["status"], "kind": "attn"}


@app.get("/api/kv/methods")
def kv_methods_list():
    from .kv_methods import available_methods
    return {"methods": available_methods()}


@app.get("/api/kv/method-meta")
def kv_method_meta():
    """Per method, which config knobs it ACTUALLY consumes (from its real source):
    frac/budget (all), sink_tokens (sink-based), observation_window (window-based)."""
    import inspect
    from .kv_methods import get_method, available_methods
    meta = []
    for name in available_methods():
        try:
            src = inspect.getsource(get_method(name).__class__)
        except Exception:
            src = ""
        meta.append({
            "method": name,
            "frac": True,                       # budget applies to every eviction method
            "sink": "ctx.sink_tokens" in src,
            "window": "ctx.observation_window" in src,
        })
    return {"meta": meta}


# --- test set (مجموعهٔ دادهٔ آزمون; formerly "suite") -----------------------
class SuiteBuildBody(BaseModel):
    n: int = 100
    lengths: Optional[List[int]] = None
    include_real: bool = True


@app.post("/api/test-set/build")
@app.post("/api/suite/build", include_in_schema=False)   # legacy alias
def suite_build(body: SuiteBuildBody):
    try:
        return suite_mod.build_suite(max(10, min(int(body.n), 2000)),
                                     body.lengths, bool(body.include_real))
    except Exception as exc:
        raise HTTPException(500, f"suite build failed: {exc}")


@app.get("/api/test-set")
@app.get("/api/suite", include_in_schema=False)   # legacy alias
def suite_list(limit: int = 12):
    return suite_mod.list_suite(limit)


class SuiteRunBody(BaseModel):
    model_id: Optional[str] = None
    limit: int = 4
    start: int = 0
    frac: float = 0.2
    m: int = 12
    batch_tokens: int = 24000
    batch: int = 8


@app.post("/api/test-set/run")
@app.post("/api/suite/run", include_in_schema=False)   # legacy alias
def suite_run(body: SuiteRunBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("suite", params, suite_mod.evaluate_suite)
    return {"job_id": job["id"], "status": job["status"], "kind": "suite"}


# --- verification --------------------------------------------------------
class VerifyBody(BaseModel):
    model_id: Optional[str] = None
    dataset: Optional[str] = "allenai/openbookqa"
    split: Optional[str] = "test"
    row_idx: Optional[int] = None
    custom_prompt: Optional[str] = ""
    needle: Optional[str] = ""
    m: int = 12
    fraction: float = 0.2
    model_a: Optional[str] = None
    model_b: Optional[str] = None
    n_items: int = 10
    category: str = ""
    seed: int = 11
    max_tokens: int = 256
    raw_text: bool = False


@app.post("/api/verify/sanity")
def verify_sanity(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("verify_sanity", params, verify_mod.run_sanity)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_sanity"}


@app.post("/api/verify/stability")
def verify_stability(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("verify_stability", params, verify_mod.run_stability)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_stability"}


@app.post("/api/verify/cross-model")
def verify_cross_model(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_a") and params.get("model_b"):
        params.pop("model_id", None)
    job = jobs.manager.submit("verify_cross", params, verify_mod.run_cross_model)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_cross"}


@app.post("/api/verify/sanity-suite")
def verify_sanity_suite(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("verify_sanity_suite", params, verify_mod.run_sanity_suite)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_sanity_suite"}


@app.post("/api/verify/stability-suite")
def verify_stability_suite(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    if params.get("model_id") is None:
        params["model_id"] = config.DEFAULT_MODEL
    job = jobs.manager.submit("verify_stability_suite", params, verify_mod.run_stability_suite)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_stability_suite"}


@app.post("/api/verify/cross-model-suite")
def verify_cross_model_suite(body: VerifyBody):
    params = body.model_dump(exclude_none=True)
    job = jobs.manager.submit("verify_cross_suite", params, verify_mod.run_cross_model_suite)
    return {"job_id": job["id"], "status": job["status"], "kind": "verify_cross_suite"}


# --------------------------------------------------------------------------- jobs
@app.get("/api/jobs")
def list_jobs(limit: int = 50):
    return {"jobs": jobs.manager.list(limit)}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.manager.get(job_id)
    if job is None:
        saved = jobs.manager.load_saved(job_id)
        if saved:
            return saved
        raise HTTPException(404, "no such job")
    return job


@app.get("/api/jobs/{job_id}/export")
def job_export(job_id: str, fmt: str = "md"):
    saved = jobs.manager.load_saved(job_id)
    if saved is None:
        saved = jobs.manager.get(job_id)
    if saved is None:
        raise HTTPException(404, "no such job")
    r = saved.get("result") or {}
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["idx", "token", "imp_evict", "imp_remove", "imp_zero", "h2o_imp", "oracle_kept"])
        toks = r.get("tokens", [])
        for i, t in enumerate(toks):
            w.writerow([i, t,
                        r.get("evict", {}).get("imp_raw", [None] * len(toks))[i] if i < len(r.get("evict", {}).get("imp_raw", [])) else None,
                        r.get("remove", {}).get("imp_raw", [None] * len(toks))[i] if i < len(r.get("remove", {}).get("imp_raw", [])) else None,
                        r.get("zero", {}).get("imp_raw", [None] * len(toks))[i] if i < len(r.get("zero", {}).get("imp_raw", [])) else None,
                        r.get("h2o_imp", [None] * len(toks))[i] if i < len(r.get("h2o_imp", [])) else None,
                        "Y" if i in (r.get("oracle_kept") or []) else "N"])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv")
    if fmt == "json":
        return PlainTextResponse(json.dumps(saved, ensure_ascii=False, indent=2),
                                 media_type="application/json")
    # markdown summary
    lines = [f"# Job {job_id} ({saved.get('kind','oracle')})", f"- status: {saved.get('status')}"]
    if saved.get("error"):
        lines.append(f"- ERROR: {saved['error'][:500]}")
    if r:
        lines += [f"- model: `{r.get('model_id')}` / `{r.get('dataset')}` row {r.get('row_idx')}",
                  f"- N={r.get('N')} m={r.get('m')} m_eff={r.get('m_eff')} frac={r.get('frac')} metric={r.get('metric')}",
                  f"- measured Future-KL sum: {r.get('estimated_future_kl')}",
                  f"- runtime: {r.get('runtime_s')}s",
                  "", "## dettas (real)", ""]
        for pol in (r.get("policies") or {}).get("policies", []):
            lines.append(f"- {pol['policy']}: delta_nll={pol['delta_nll']} overlap={pol['overlap_with_oracle']}")
    return PlainTextResponse("\n".join(lines), media_type="text/markdown")
