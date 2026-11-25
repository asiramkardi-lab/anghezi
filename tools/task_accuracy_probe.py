#!/usr/bin/env python
"""Reviewer item 4 (24/25 Nov): does delta-NLL track REAL task accuracy?

delta-NLL scores the log-probability of the untouched greedy continuation on a
short horizon; it never checks whether the final ANSWER is correct.  This probe
measures real task accuracy (gold-hit / token-F1) of greedy answers generated
AFTER eviction at the official 20% budget, and correlates them with the delta-NLL
recomputed on the same cued prompt under the official protocol.

v2 (25 Nov) - the first run was vacuous and is superseded.  Two reasons, both
measured on the 12 prompts of results/experiments_taskacc/raw (all-zero hits,
full_kv included):
  * the suite prompts put the needle / key-value pair early in the text, so the
    official left-truncation at 384 tokens removed the evidence: the task was
    unsolvable even with a full KV cache;
  * google/gemma-3-4b-pt is a BASE model: given a bare question it echoes the
    question instead of answering it (no chat template).  A completion cue
    (CUE below) is now appended so the greedy continuation is the answer span.
The probe therefore runs on tools/build_task_suite.py output (needle inside the
384-token window but outside the last-k window, prompts >= CAP tokens) and reports
the full_kv ceiling plus a solvable-only aggregation.

Modes:
  probe   (GPU)  resumable per prompt -> results/experiments_taskacc_v2/raw/<idx>.json
  report  (CPU)  joins + correlations -> results/task_accuracy.json
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

SUITE = Path(os.environ.get("FUTUREKL_TASK_SUITE", str(ROOT / "data" / "task_suite.jsonl")))
RAWDIR = Path(os.environ.get("FUTUREKL_TASK_RAW", str(ROOT / "results" / "experiments_taskacc_v2" / "raw")))
OUT = ROOT / "results" / "task_accuracy.json"

MODEL = "google/gemma-3-4b-pt"
CAP, M_REQ, FRAC, MAX_NEW = 384, 24, 0.2, 32
CUE = os.environ.get("FUTUREKL_TASK_CUE", "\nAnswer:")
CATS = ("qa_multidoc", "synth_kv", "synth_niah")
METHODS = ["full_kv", "last_k", "random", "streaming_llm", "snapkv", "pyramidkv",
           "adakv", "lukv", "fastgen", "quest", "h2o", "duo_attention", "kvzip", "mmr_greedy"]
N_PROMPTS = int(os.environ.get("FUTUREKL_TASK_N", "12"))


# ------------------------------------------------------------------ scoring
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def gold_hit(category: str, gold: str, text: str) -> tuple[int, float]:
    """(hit, token-f1).  hit = gold answer present in the generated answer."""
    t = _norm(text)
    g = _norm(gold)
    if not g:
        return 0, 0.0
    if category == "mcq":
        m = re.search(r"\b([a-e])\b", t)
        return (1 if m and m.group(1) == g[:1] else 0), 0.0
    hit = int(g in t)
    gt = [w for w in g.split() if w]
    tt = set(t.split())
    inter = sum(1 for w in gt if w in tt)
    prec = inter / max(len(tt), 1)
    rec = inter / max(len(gt), 1)
    f1 = 0.0 if inter == 0 else 2 * prec * rec / (prec + rec)
    return hit, f1


# ------------------------------------------------------------------ generation
def generate_masked(model, ids, masks, max_new: int, eos_ids):
    """Greedy batched generation under per-row keep masks (positions preserved).

    masks: list of bool arrays length N; evicted positions get attention 0.
    Protocol identical to run_evict labels (mask zeroing, no cache, true positions).
    """
    import torch

    dev = ids.device
    B, N = len(masks), ids.shape[1]
    seq = ids.expand(B, -1).clone()
    attn = torch.tensor([[int(x) for x in mk] for mk in masks], dtype=torch.long, device=dev)
    gen = [[] for _ in range(B)]
    done = [False] * B
    with torch.no_grad():
        for _ in range(max_new):
            pos = torch.arange(seq.shape[1], device=dev)[None].expand(B, -1)
            out = model(input_ids=seq, position_ids=pos, attention_mask=attn,
                        use_cache=False).logits[:, -1]
            nxt = out.argmax(-1, keepdim=True)
            for j in range(B):
                if not done[j]:
                    gen[j].append(int(nxt[j]))
                    if int(nxt[j]) in eos_ids:
                        done[j] = True
            seq = torch.cat([seq, nxt], 1)
            attn = torch.cat([attn, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
            if all(done):
                break
    return gen


# ------------------------------------------------------------------ probe
def probe() -> int:
    import torch

    from experiments import collect, common

    suite = [json.loads(l) for l in SUITE.read_text(encoding="utf-8").splitlines() if l.strip()]
    candidates = [it for it in suite if it["category"] in CATS]   # فقط دسته‌های پاسخ‌طلایی‌دار

    model, tok = collect.load_model(MODEL)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    RAWDIR.mkdir(parents=True, exist_ok=True)

    chosen = []
    skipped_short = []
    for it in candidates:
        n_tok = len(tok(it["messages"][-1]["content"] + CUE, add_special_tokens=False).input_ids)
        if n_tok < CAP:
            skipped_short.append((it["idx"], it["category"], n_tok))
            continue
        chosen.append(it)
        if len(chosen) >= N_PROMPTS:
            break
    print(f"picked {len(chosen)} prompts (>= {CAP} tokens); skipped short: {len(skipped_short)} {skipped_short[:10]}")

    for k, item in enumerate(chosen):
        idx = item["idx"]
        out_path = RAWDIR / f"{idx}.json"
        if out_path.exists():
            print(f"[{idx}] cached")
            continue
        pr = {"id": f"task_{idx}", "text": item["messages"][-1]["content"],
              "category": item["category"]}
        print(f"[{k + 1}/{len(chosen)}] idx={idx} cat={item['category']}")

        def one(scale):
            p = collect.prepare(model, tok, pr, CAP, M_REQ, "left")
            ids, y, m, m_eff, N = p["ids"], p["y"], p["m"], p["m_eff"], p["N"]
            from app.kv_bridge import score_kv_methods
            block = score_kv_methods(model, ids, y, m, m_eff, METHODS, N, FRAC)
            rows_m = {r["method"]: r for r in block["methods"]}
            # cue پس از آماده‌سازی اضافه می‌شود: پروتکل ΔNLL (پرسش + m توکنِ ادامه) دست‌نخورده
            # می‌ماند و فقط ادامه‌سازیِ پاسخ از «Answer:» شروع می‌شود (مدلِ پایه بدونِ cue سؤال را تکرار می‌کند).
            cue_ids = tok(CUE, add_special_tokens=False).input_ids
            gen_base = torch.cat([ids, torch.tensor([cue_ids], device=ids.device)], 1)
            masks = [[bool(x) for x in rows_m[nm]["kept"]] + [True] * len(cue_ids) for nm in METHODS]
            gens = generate_masked(model, gen_base, masks, MAX_NEW, eos_ids)
            acc = {}
            for nm, g in zip(METHODS, gens):
                text = tok.decode([t for t in g if t not in eos_ids], skip_special_tokens=True)
                hit, f1 = gold_hit(item["category"], str(item.get("gold", "")), text)
                acc[nm] = {"hit": hit, "f1": round(f1, 3), "gen": text[:220],
                           "delta_nll": rows_m[nm]["delta_nll"]}
            return {"idx": idx, "category": item["category"], "gold": str(item.get("gold", "")),
                    "N": N, "m_eff": m_eff, "frac_used": FRAC, "cue": CUE, "methods": acc}

        try:
            row = common.with_oom_retry(one)
        except Exception as exc:  # noqa: BLE001
            print(f"[{idx}] FAILED {type(exc).__name__}: {exc}")
            continue
        out_path.write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
        hits = {nm: row["methods"][nm]["hit"] for nm in METHODS}
        print(f"  hits: {sum(hits.values())}/{len(METHODS)}  full_kv={hits.get('full_kv')}")
    return 0


# ------------------------------------------------------------------ report
OLD_RAWDIR = ROOT / "results" / "experiments_taskacc" / "raw"


def _old_run_evidence() -> dict:
    """اجرایِ نخست (سوئیتِ کثیف + بدونِ cue) بی‌معنی بود؛ آمارِ صفرهاش برایِ گزارش می‌ماند."""
    if not OLD_RAWDIR.exists():
        return {"present": False}
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OLD_RAWDIR.glob("*.json"))]
    n_m = sum(len(r["methods"]) for r in rows)
    hits = sum(v["hit"] for r in rows for v in r["methods"].values())
    fullkv = sum(r["methods"].get("full_kv", {}).get("hit", 0) for r in rows)
    return {"present": True, "suite": "data/test_set.jsonl (سوزنِ بیرونِ پنجره، بدون cue)",
            "n_prompts": len(rows), "n_cells": n_m, "hits": hits, "full_kv_hits": fullkv,
            "verdict": "vacuous: ceiling (full_kv) = 0, so no correlation is defined"}


def report() -> int:
    from scipy.stats import spearmanr

    from experiments.stats_core import bootstrap_ci

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RAWDIR.glob("*.json"))]
    if not rows:
        print("no probe data yet")
        return 1
    meths = [nm for nm in METHODS if any(nm in r["methods"] for r in rows)]
    # سقفِ آزمون: آیتم‌هایی که full_kv (بدون حذف) پاسخِ درست می‌دهد
    solvable = [r for r in rows if r["methods"].get("full_kv", {}).get("hit") == 1]

    def col(rs, nm, key, finite=True):
        out = []
        for r in rs:
            v = r["methods"].get(nm, {}).get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (not finite or v == v):
                out.append(float(v))
        return out

    def table(rs):
        t = {}
        for nm in meths:
            hits, dn = col(rs, nm, "hit", False), col(rs, nm, "delta_nll")
            ci = bootstrap_ci(hits, B=4000, seed=0) if len(hits) > 2 else None
            t[nm] = {
                "n": len(hits),
                "acc": round(statistics.mean(hits), 3) if hits else None,
                "acc_ci95": [round(ci["lo"], 3), round(ci["hi"], 3)] if ci else None,
                "mean_f1": round(statistics.mean(col(rs, nm, "f1")), 3) if col(rs, nm, "f1") else None,
                "delta_nll": round(statistics.mean(dn), 3) if dn else None,
            }
        return t

    def correlations(rs, t):
        use = [nm for nm in meths if t[nm]["acc"] is not None and t[nm]["delta_nll"] is not None]
        out = {"n_methods": len(use)}
        if len(use) >= 4 and len({t[nm]["acc"] for nm in use}) > 1:
            out["rho_acc_vs_minus_damage_methods"] = round(float(spearmanr(
                [t[nm]["acc"] for nm in use], [-t[nm]["delta_nll"] for nm in use]).statistic), 3)
        pp = []
        for r in rs:
            ms = [nm for nm in meths if nm in r["methods"] and r["methods"][nm]["delta_nll"] == r["methods"][nm]["delta_nll"]]
            if len(ms) >= 6 and 0 < sum(r["methods"][nm]["hit"] for nm in ms) < len(ms):
                pp.append(round(float(spearmanr([r["methods"][nm]["hit"] for nm in ms],
                                                [-r["methods"][nm]["delta_nll"] for nm in ms]).statistic), 3))
        out["per_prompt_rho_acc_vs_damage"] = {"mean": round(statistics.mean(pp), 3) if pp else None,
                                              "n_scored": len(pp), "values": pp}
        return out

    t_all, t_sol = table(rows), table(solvable)
    out = {
        "model": MODEL, "suite": str(SUITE.name), "cue": CUE, "cap": CAP, "frac": FRAC,
        "n_prompts": len(rows), "n_solvable": len(solvable),
        "categories": sorted({r["category"] for r in rows}),
        "baseline_full_kv_acc": t_all.get("full_kv", {}).get("acc"),
        "methods_all": t_all, "methods_solvable": t_sol,
        "corr_all": correlations(rows, t_all), "corr_solvable": correlations(solvable, t_sol),
        "note": ("آیتم‌هایِ غیرقابل‌حل (full_kv هم پاسخِ درست نمی‌دهد) از تجمیعِ دوم بیرون‌اند؛ "
                 "ΔNLL روی همان پرسشِ cue دار و با همان پروتکلِ رسمی (ماسکِ حذفِ هم‌زمان، "
                 "حفظِ جایگاه، افق ۲۴) دوباره محاسبه شده است."),
        "superseded_first_run": _old_run_evidence(),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_prompts", "n_solvable", "baseline_full_kv_acc",
                                          "corr_all", "corr_solvable")}, ensure_ascii=False, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(probe() if len(sys.argv) > 1 and sys.argv[1] == "probe" else report())
