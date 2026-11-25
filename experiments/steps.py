"""One CLI for every experiment step:   python -m experiments.steps <step> [--profile quick|full] ...

Each step: (1) collect raw data (resumable, per prompt)  (2) analyse  (3) write <out>/<step>/result.json.
Exit code: 0 ok, 2 partial (some prompts failed but a result exists), 1 hard failure.
FUTUREKL_FAKE=1 replaces the GPU parts by synthetic data (pipeline test only; results are stamped synthetic)."""
from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from . import analysis, common, synthetic
from .stats_core import bootstrap_ci, nanmean, spearman

PROFILES = {
    "quick": dict(x1=dict(n=3, cap=256, m=16), x2=dict(n=6, cap=256, m=16), x6=dict(n=4, cap=256, m=16),
                  x9=dict(n=4, cap=256, m=16), div=dict(n=6, cap=256, m=16),
                  x5=dict(n=6, cap=256, m=16, fracs=[0.1, 0.2, 0.4]),
                  x3=dict(n=6, caps=[512], ms=[16, 32], cats=["synth_kv", "qa_multidoc"]),
                  matrix=dict(n=6, cap=256, m=16, models=1), surrogate=dict(n=8, cap=256, m=16),
                  evict_matrix=dict(n=3, cap=256, m=16, frac=0.2)),
    "full": dict(x1=dict(n=6, cap=768, m=32), x2=dict(n=30, cap=512, m=32), x6=dict(n=12, cap=512, m=32),
                 x9=dict(n=12, cap=384, m=32), div=dict(n=24, cap=384, m=24),
                 x5=dict(n=24, cap=384, m=24, fracs=[0.05, 0.1, 0.2, 0.3, 0.5]),
                 x3=dict(n=8, caps=[1024, 4000], ms=[32, 100], cats=["synth_kv", "synth_niah", "qa_multidoc", "mcq"]),
                 matrix=dict(n=48, cap=384, m=24, models=3), surrogate=dict(n=60, cap=1024, m=64),
                 evict_matrix=dict(n=50, cap=384, m=24, frac=0.2)),
}
DEFAULT_MODELS = ["google/gemma-3-4b-pt", "Qwen/Qwen2.5-3B-Instruct", "NousResearch/Hermes-3-Llama-3.1-8B"]
FAKE = os.environ.get("FUTUREKL_FAKE") == "1"


def _model():
    return os.environ.get("FUTUREKL_MODEL") or DEFAULT_MODELS[0]


def _models(k):
    env = os.environ.get("FUTUREKL_MODELS")
    return ([m.strip() for m in env.split(",") if m.strip()] if env else DEFAULT_MODELS)[:k]


def _side():
    return os.environ.get("FUTUREKL_TRUNCATE_SIDE", "right")


def _errors(name):
    p = common.step_dir(name) / "errors.jsonl"
    return sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0


def _finish(name, result, n_expected):
    result["n_errors"] = _errors(name)
    result["n_expected_prompts"] = n_expected
    status = "ok" if result["n_errors"] == 0 else "partial"
    common.save_result(name, result, status=status, synthetic=FAKE)
    print(f"[{name}] {status}: verdict={result.get('verdict')} errors={result['n_errors']}")
    return 0 if status == "ok" else 2


# ----------------------------------------------------------------------------- raw-collector steps
def step_x1(p, analyze_only):
    cfg, raw = p["x1"], common.step_dir("x1") / "raw"
    if FAKE:
        for i, d in enumerate(synthetic.fake_x1(cfg["n"])):
            common.save_raw(raw, f"f{i}", {f"D__{k}": v for k, v in d["D"].items()}, {"id": f"f{i}", "N": d["N"]})
    elif not analyze_only:
        from . import collect
        collect.collect_x1(_model(), collect.select_prompts(cfg["n"], 7), cfg["cap"], cfg["m"], _side(), raw)
    prompts = [{"N": mt["N"], "D": {k[3:]: v for k, v in a.items() if k.startswith("D__")}} for mt, a in common.load_raws(raw)]
    if not prompts:
        raise RuntimeError("no X1 raw data was produced")
    return _finish("x1", analysis.analyze_x1(prompts), cfg["n"])


def step_x2(p, analyze_only):
    cfg, raw = p["x2"], common.step_dir("x2") / "raw"
    if FAKE:
        for i, d in enumerate(synthetic.fake_x2(cfg["n"])):
            common.save_raw(raw, f"f{i}", {"remove_D": d["remove_D"], "swap_D": d["swap_D"], "h2o": d["h2o"]},
                            {"id": f"f{i}", "N": d["N"], "category": d["category"]})
    elif not analyze_only:
        from . import collect
        collect.collect_x2(_model(), collect.select_prompts(cfg["n"], 42), cfg["cap"], cfg["m"], _side(), raw)
    prompts = [{"N": mt["N"], "category": mt.get("category", ""), "remove_D": a["remove_D"], "swap_D": a["swap_D"],
                "h2o": a.get("h2o")} for mt, a in common.load_raws(raw)]
    if not prompts:
        raise RuntimeError("no X2 raw data was produced")
    return _finish("x2", analysis.analyze_x2(prompts), cfg["n"])


def step_x6(p, analyze_only):
    cfg, raw = p["x6"], common.step_dir("x6") / "raw"
    if FAKE:
        for i, d in enumerate(synthetic.fake_x6(cfg["n"])):
            common.save_raw(raw, f"f{i}", {f"D__{k}": v for k, v in d["D"].items()},
                            {"id": f"f{i}", "N": d["N"], "category": d["category"], "sanity": d["sanity"]})
    elif not analyze_only:
        from . import collect
        collect.collect_x6(_model(), collect.select_prompts(cfg["n"], 11), cfg["cap"], cfg["m"], _side(), raw)
    prompts = [{"N": mt["N"], "category": mt.get("category", ""), "sanity": mt.get("sanity", {}),
                "D": {k[3:]: v for k, v in a.items() if k.startswith("D__")}} for mt, a in common.load_raws(raw)]
    if not prompts:
        raise RuntimeError("no X6 raw data was produced")
    return _finish("x6", analysis.analyze_x6(prompts), cfg["n"])


def step_x9(p, analyze_only):
    cfg, raw = p["x9"], common.step_dir("x9") / "raw"
    if FAKE:
        for i, d in enumerate(synthetic.fake_x9(cfg["n"])):
            common.save_raw(raw, f"f{i}", {f"imp__{k}": v["imp"] for k, v in d["variants"].items()},
                            {"id": d["id"], "N": d["N"], "category": d["category"],
                             "variants": {k: {"m_eff": v["m_eff"], "edit": v["edit"]} for k, v in d["variants"].items()}})
    elif not analyze_only:
        from . import collect
        collect.collect_x9(_model(), collect.select_prompts(cfg["n"], 5), cfg["cap"], cfg["m"], _side(), raw)
    prompts = []
    for mt, a in common.load_raws(raw):
        prompts.append({"id": mt["id"], "N": mt["N"], "category": mt.get("category", ""),
                        "variants": {k: {"edit": v["edit"], "m_eff": v["m_eff"], "imp": a[f"imp__{k}"]}
                                     for k, v in mt["variants"].items()}})
    if not prompts:
        raise RuntimeError("no X9 raw data was produced")
    return _finish("x9", analysis.analyze_x9(prompts), cfg["n"])


# ----------------------------------------------------------------------------- paper_bench based steps
def _bench(tag, model, n, cap, m, **extra):
    """Run paper_bench once; cache the raw result JSON (resumable)."""
    path = common.step_dir(tag.split("__")[0]) / "raw" / f"{tag}.json"
    if path.exists():
        return common.read_json(path)
    if FAKE:
        res = _fake_bench(n, extra.get("seed_offset", 0))
    else:
        common.ensure_backend_path()
        from app.paper_bench import run_paper_bench
        params = {"model_id": model, "n_items": n, "max_tokens": cap, "m": m, "seed": 11, **extra}
        res = common.with_oom_retry(lambda sc: _bench_call(run_paper_bench, params, sc))
    common.write_json(path, res)
    return res


def _bench_call(fn, params, scale):
    from app import config
    old = (config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH)
    config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH = max(1, old[0] // scale), max(1, old[1] // scale)
    try:
        return fn(params)
    finally:
        config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH = old


def _fake_bench(n, off=0):
    rng = np.random.default_rng(100 + off)
    names = ["h2o", "snapkv", "streaming_llm", "lukv", "fastgen", "kivi", "last_k", "random", "full_kv"]
    items = []
    for _ in range(n):
        base = rng.normal(0.3, 0.2)
        ms = {}
        for nm in names:
            sp = None if nm in ("last_k", "random", "full_kv") else float(np.clip(base + rng.normal(0, .15) - (0.9 if nm in ("h2o", "kivi") else 0), -1, 1))
            ms[nm] = {"spearman": sp, "jaccard": float(np.clip(rng.random() * .4 + (.35 if nm in ("last_k", "streaming_llm") else .1), 0, 1)),
                      "delta_nll": float(2 - (sp or 0) * .3 + rng.normal(0, .2))}
        items.append({"methods": ms})
    return {"items": items, "model_id": "fake"}


def _mean_by_method(res, metric):
    from .matrix_stats import _table
    return {k: nanmean(v) for k, v in _table(res, metric).items()}


def _rank_agreement(a: dict, b: dict) -> float:
    # methods without per-token scores (full_kv/first_k/last_k) carry None; pairing them
    # poisons spearman with NaN and silently breaks the div/x5 verdicts -> keep finite pairs only
    keys = sorted(set(a) & set(b))
    xs = [(a[k], b[k]) for k in keys
          if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
          and math.isfinite(a[k]) and math.isfinite(b[k])]
    if len(xs) < 5:
        return float("nan")
    return spearman([x for x, _ in xs], [y for _, y in xs])


def step_div(p, analyze_only):
    cfg = p["div"]
    runs = {mt: _bench(f"div__{mt}", _model(), cfg["n"], cfg["cap"], cfg["m"], metric=mt, seed_offset=i)
            for i, mt in enumerate(("kl", "reverse_kl", "jsd"))}
    means = {mt: _mean_by_method(r, "spearman") for mt, r in runs.items()}
    out = {"mean_spearman_by_method": means,
           "ranking_agreement_vs_kl": {mt: _rank_agreement(means["kl"], means[mt]) for mt in ("reverse_kl", "jsd")}}
    worst = min(v for v in out["ranking_agreement_vs_kl"].values() if v is not None) if out["ranking_agreement_vs_kl"] else float("nan")
    out["verdict"] = "robust_to_divergence" if worst > 0.9 else "divergence_sensitive"
    return _finish("div", out, cfg["n"])


def step_x5(p, analyze_only):
    cfg = p["x5"]
    runs = {f: _bench(f"x5__frac{f}", _model(), cfg["n"], cfg["cap"], cfg["m"], frac=f, seed_offset=int(f * 100))
            for f in cfg["fracs"]}
    jac = {str(f): _mean_by_method(r, "jaccard") for f, r in runs.items()}
    rho = {str(f): _mean_by_method(r, "spearman") for f, r in runs.items()}
    top = {f: sorted(v, key=lambda k: -v[k])[:3] for f, v in jac.items()}
    ref = "0.2" if "0.2" in jac else sorted(jac)[0]
    agree = {f: _rank_agreement(jac[ref], jac[f]) for f in jac if f != ref}
    out = {"mean_jaccard": jac, "mean_spearman": rho, "top3_by_jaccard": top, "ranking_agreement_vs_ref": agree,
           "ref_fraction": ref,
           "verdict": "ranking_stable_across_budgets" if agree and min(agree.values()) > 0.8 else "budget_sensitive"}
    return _finish("x5", out, cfg["n"])


def step_matrix(p, analyze_only):
    cfg = p["matrix"]
    from .matrix_stats import analyze_matrix
    out = {"per_model": {}}
    for i, mid in enumerate(_models(cfg["models"])):
        res = _bench(f"matrix__{mid.split('/')[-1]}", mid, cfg["n"], cfg["cap"], cfg["m"], seed_offset=i)
        out["per_model"][mid] = analyze_matrix(res, mid)
    crit = [v["criterion_validity"]["verdict"] for v in out["per_model"].values()]
    out["verdict"] = "criterion_supported" if all(c == "supported" for c in crit) else "criterion_not_established"
    return _finish("matrix", out, cfg["n"])


def step_x3(p, analyze_only):
    cfg, out_cells = p["x3"], {}
    common.ensure_backend_path()
    for cap in cfg["caps"]:
        for m in cfg["ms"]:
            for cat in cfg["cats"]:
                tag = f"x3__cap{cap}_m{m}_{cat}"
                path = common.step_dir("x3") / "raw" / f"{tag}.json"
                if path.exists():
                    res = common.read_json(path)
                elif FAKE:
                    rng = np.random.default_rng(cap + m)
                    res = {"mean_top": 1.2 + rng.random(), "mean_random": .6, "mean_bottom": .05, "verdict": "strong", "verdict_v2": "strong", "n_ok": cfg["n"]}
                    common.write_json(path, res)
                else:
                    try:
                        from app.verify import run_sanity_suite
                        res = common.with_oom_retry(lambda sc: _bench_call(run_sanity_suite, {
                            "model_id": _model(), "category": cat, "n_items": cfg["n"], "seed": 7, "m": m,
                            "max_tokens": cap, "fraction": 0.2}, sc))
                        common.write_json(path, res)
                    except Exception as e:                    # noqa: BLE001  keep the grid going
                        common.log_error("x3", tag, e)
                        continue
                out_cells[f"cap{cap}|m{m}|{cat}"] = {
                    "mean_top": (res.get("top") or {}).get("mean"),
                    "mean_random": (res.get("random") or {}).get("mean"),
                    "mean_bottom": (res.get("bottom") or {}).get("mean"),
                    "verdict": res.get("verdict"), "verdict_v2": res.get("verdict_v2"),
                    "verdict_legacy_1p5x": res.get("verdict_legacy_1p5x"),
                    "n_ok": sum(1 for r in res.get("rows", []) if "error" not in r)}
    n_strong = sum(1 for c in out_cells.values() if (c.get("verdict_v2") or c.get("verdict")) == "strong")
    by_cap = {}
    for key, c in out_cells.items():
        cap = key.split("|")[0]
        by_cap.setdefault(cap, []).append((c.get("verdict_v2") or c.get("verdict")) == "strong")
    out = {"cells": out_cells, "n_cells": len(out_cells), "n_strong": n_strong,
           "strong_rate_by_cap": {k: float(np.mean(v)) for k, v in by_cap.items()},
           "verdict": "inconsistency_explained_by_cap" if len(by_cap) > 1 and max(np.mean(v) for v in by_cap.values()) - min(np.mean(v) for v in by_cap.values()) > 0.4 else "inconsistency_not_explained_by_cap"}
    return _finish("x3", out, len(out_cells))


def step_surrogate(p, analyze_only):
    from .surrogate_analysis import analyze_dataset
    root = common.BACKEND / "artifacts" / "learned" / "datasets"
    out = {"existing": {}, "rebuilt": None}
    old = root / "14d946a0a0"
    if old.exists():
        out["existing"] = analyze_dataset(old)
    if not FAKE and not analyze_only:
        # the CPU analysis of the existing dataset is already in `out`; a failed rebuild (no GPU, no model)
        # must not throw it away -> the step ends as "partial" instead of "failed".
        try:
            common.ensure_backend_path()
            cfg = p["surrogate"]
            from app.learned import run_build_dataset
            params = {"model_id": _model(), "source": "suite", "n_items": cfg["n"], "m": cfg["m"], "max_units": 0,
                      "max_tokens": cfg["cap"], "seed": 11, "truncate_side": "left"}
            res = common.with_oom_retry(lambda sc: _bench_call(run_build_dataset, params, sc))
            dsid = res.get("dataset_id")
            if dsid and (root / dsid).exists():
                out["rebuilt"] = analyze_dataset(root / dsid)
                out["rebuilt_dataset_id"] = dsid
        except Exception as e:                                       # noqa: BLE001
            common.log_error("surrogate", "rebuild", e)
    main = out["rebuilt"] or out["existing"]
    out["verdict"] = main.get("verdict", "no_data") if main else "no_data"
    return _finish("surrogate", out, 1)


def step_evict_matrix(p, analyze_only):
    """Review round-6 section 2.1: the full method matrix judged by the EVICT oracle.

    Only the teacher labels change (run_evict instead of run_remove); delta-NLL is
    scheme-independent.  Compared against the remove-based matrix through
    FUTUREKL_MATRIX_BASE (path to that result.json): cross-method rho plus whether
    each "last_k beats X" claim survives under the evict judge.  Report-only step
    (no pre-registered threshold; exploratory per PREREGISTRATION.md).
    """
    cfg = p["evict_matrix"]
    from .matrix_stats import analyze_matrix
    mid = _models(1)[0]
    tag = f"evict_matrix__{mid.split('/')[-1]}"
    if analyze_only:
        res = common.read_json(common.step_dir("evict_matrix") / "raw" / f"{tag}.json")
    else:
        res = _bench(tag, mid, cfg["n"], cfg["cap"], cfg["m"], frac=cfg["frac"], scheme="evict")
    out = {"scheme": "evict", "cap": cfg["cap"], "m": cfg["m"], "frac": cfg["frac"],
           "per_model": {mid: analyze_matrix(res, mid)}}
    base_env = os.environ.get("FUTUREKL_MATRIX_BASE", "")
    if base_env and Path(base_env).exists():
        base = common.read_json(base_env)
        bm = base.get("result", base).get("per_model", {}).get(mid, {}).get("methods", {})
        em = out["per_model"][mid]["methods"]
        names = sorted(set(bm) & set(em))
        b = {k: bm[k]["spearman"]["mean"] for k in names}
        e = {k: em[k]["spearman"]["mean"] for k in names}
        keep, flip = [], []
        for k in names:
            vals = [b.get("last_k"), b.get(k), e.get("last_k"), e.get(k)]
            if k == "last_k" or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
                continue
            (keep if (b["last_k"] > b[k]) == (e["last_k"] > e[k]) else flip).append(k)
        out["vs_remove"] = {"baseline": base_env, "n_common_methods": len(names),
                            "spearman_remove_vs_evict": _rank_agreement(b, e),
                            "last_k_claims_kept": sorted(keep), "last_k_claims_flipped": sorted(flip)}
    out["verdict"] = "report_only"
    return _finish("evict_matrix", out, cfg["n"])


STEPS = {"x1": step_x1, "x2": step_x2, "x6": step_x6, "x9": step_x9, "div": step_div, "x5": step_x5,
         "matrix": step_matrix, "x3": step_x3, "surrogate": step_surrogate,
         "evict_matrix": step_evict_matrix}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=sorted(STEPS))
    ap.add_argument("--profile", default=os.environ.get("FUTUREKL_PROFILE", "quick"), choices=sorted(PROFILES))
    ap.add_argument("--analyze-only", action="store_true", help="skip GPU collection, analyse existing raw data")
    a = ap.parse_args(argv)
    prof = PROFILES[a.profile]
    if os.environ.get("FUTUREKL_N"):        # --n N: force the prompt count of every step (cap/m keep profile values)
        n = max(1, int(os.environ["FUTUREKL_N"]))
        prof = {k: ({**v, "n": n} if "n" in v else dict(v)) for k, v in prof.items()}
    if os.environ.get("FUTUREKL_M"):        # FUTUREKL_M=M: force the horizon of every step (n/cap keep profile values)
        m = max(1, int(os.environ["FUTUREKL_M"]))
        prof = {k: ({**v, "m": m} if "m" in v else dict(v)) for k, v in prof.items()}
    try:
        return STEPS[a.step](prof, a.analyze_only)
    except Exception as e:                                         # noqa: BLE001
        traceback.print_exc()
        common.save_result(a.step, {}, status="failed", error=f"{type(e).__name__}: {e}", synthetic=FAKE)
        return 1


if __name__ == "__main__":
    sys.exit(main())
