#!/usr/bin/env python
"""Reviewer item 4 (24 Nov): does delta-NLL track REAL task accuracy?

delta-NLL scores the log-probability of the untouched greedy continuation on a
short horizon; it never checks whether the final ANSWER is correct.  This probe
measures real task accuracy (gold-hit / token-F1) of greedy answers generated
AFTER eviction at the official 20% budget, on the four gold-answered categories
(math_cot, qa_multidoc, synth_kv, synth_niah), using the SAME prompts and masks
as the official matrix run (prompt idx and stored per-method delta_nll / rho are
joined from results/experiments_full_20261120/matrix/raw).

Modes:
  probe   (GPU)  resumable per prompt -> results/experiments_taskacc/raw/<idx>.json
  report  (CPU)  joins + correlations -> results/task_accuracy.json
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MATRIX_RAW = ROOT / "results" / "experiments_full_20261120" / "matrix" / "raw" / "matrix__gemma-3-4b-pt.json"
SUITE = ROOT / "data" / "test_set.jsonl"
RAWDIR = ROOT / "results" / "experiments_taskacc" / "raw"
OUT = ROOT / "results" / "task_accuracy.json"

MODEL = "google/gemma-3-4b-pt"
CAP, M_REQ, FRAC, MAX_NEW = 384, 24, 0.2, 32
CATS = ("math_cot", "qa_multidoc", "synth_kv", "synth_niah")
METHODS = ["full_kv", "last_k", "random", "streaming_llm", "snapkv", "pyramidkv",
           "adakv", "lukv", "fastgen", "quest", "h2o", "duo_attention", "kvzip", "mmr_greedy"]
N_PROMPTS = 12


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
    from experiments import collect, common

    raw = json.loads(MATRIX_RAW.read_text(encoding="utf-8"))
    suite = {int(json.loads(l)["idx"]): json.loads(l)
             for l in SUITE.read_text(encoding="utf-8").splitlines() if l.strip()}
    picked = []
    for it in raw["items"]:
        if it.get("category") in CATS and it.get("methods"):
            picked.append(it)
        if len(picked) >= N_PROMPTS:
            break
    stored_by_idx = {it["idx"]: it for it in raw["items"]}

    model, tok = collect.load_model(MODEL)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    RAWDIR.mkdir(parents=True, exist_ok=True)

    for k, it in enumerate(picked):
        idx = it["idx"]
        out_path = RAWDIR / f"{idx}.json"
        if out_path.exists():
            print(f"[{idx}] cached")
            continue
        item = suite[idx]
        pr = {"id": f"suite_{idx}", "text": item["messages"][-1]["content"],
              "category": item["category"]}
        print(f"[{k + 1}/{len(picked)}] idx={idx} cat={item['category']}")

        def one(scale):
            p = collect.prepare(model, tok, pr, CAP, M_REQ, "left")
            ids, y, m, m_eff, N = p["ids"], p["y"], p["m"], p["m_eff"], p["N"]
            from app.kv_bridge import score_kv_methods
            block = score_kv_methods(model, ids, y, m, m_eff, METHODS, N, FRAC)
            rows_m = {r["method"]: r for r in block["methods"]}
            masks = [[bool(x) for x in rows_m[nm]["kept"]] for nm in METHODS]
            gens = generate_masked(model, ids, masks, MAX_NEW, eos_ids)
            acc = {}
            for nm, g in zip(METHODS, gens):
                text = tok.decode([t for t in g if t not in eos_ids], skip_special_tokens=True)
                hit, f1 = gold_hit(item["category"], str(item.get("gold", "")), text)
                st = stored_by_idx[idx]["methods"].get(nm) or {}
                acc[nm] = {"hit": hit, "f1": round(f1, 3), "gen": text[:220],
                           "delta_nll": rows_m[nm]["delta_nll"],
                           "delta_nll_stored": st.get("delta_nll"),
                           "rho_stored": st.get("spearman")}
            return {"idx": idx, "category": item["category"], "gold": str(item.get("gold", "")),
                    "N": N, "m_eff": m_eff, "frac_used": FRAC, "methods": acc}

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
def report() -> int:
    from scipy.stats import spearmanr

    from experiments.stats_core import bootstrap_ci

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RAWDIR.glob("*.json"))]
    if not rows:
        print("no probe data yet")
        return 1
    meths = [nm for nm in METHODS if any(nm in r["methods"] for r in rows)]

    def col(nm, key, finite=True):
        out = []
        for r in rows:
            v = r["methods"].get(nm, {}).get(key)
            if isinstance(v, (int, float)) and (not finite or v == v):
                out.append(float(v))
        return out

    mtable, per_prompt = {}, []
    for nm in meths:
        hits, d_new, d_old = col(nm, "hit", False), col(nm, "delta_nll"), col(nm, "delta_nll_stored")
        rho = col(nm, "rho_stored")
        mtable[nm] = {
            "n": len(hits),
            "acc": round(statistics.mean(hits), 3) if hits else None,
            "acc_ci": [round(x, 3) for x in bootstrap_ci(hits, B=2000, seed=0)] if len(hits) > 2 else None,
            "mean_f1": round(statistics.mean(col(nm, "f1")), 3) if col(nm, "f1") else None,
            "delta_nll": round(statistics.mean(d_old), 3) if d_old else None,
            "rho_judge": round(statistics.mean(rho), 3) if rho else None,
        }
    with_dn = [nm for nm in meths if mtable[nm]["acc"] is not None and mtable[nm]["delta_nll"] is not None]
    rho_dn = float(spearmanr([mtable[nm]["acc"] for nm in with_dn],
                             [-mtable[nm]["delta_nll"] for nm in with_dn]).statistic)
    with_rho = [nm for nm in with_dn if mtable[nm]["rho_judge"] is not None]
    rho_judge_acc = float(spearmanr([mtable[nm]["rho_judge"] for nm in with_rho],
                                    [mtable[nm]["acc"] for nm in with_rho]).statistic)
    per_prompt = []
    for r in rows:
        ms = [nm for nm in meths if nm in r["methods"]
              and r["methods"][nm]["rho_stored"] is not None]
        if len(ms) >= 6 and 0 < sum(r["methods"][nm]["hit"] for nm in ms) < len(ms):
            per_prompt.append(round(float(spearmanr(
                [r["methods"][nm]["hit"] for nm in ms],
                [-r["methods"][nm]["delta_nll_stored"] for nm in ms]).statistic), 3))
    dn_probe = [(r["methods"][nm]["delta_nll"], r["methods"][nm]["delta_nll_stored"])
                for r in rows for nm in meths
                if isinstance(r["methods"].get(nm, {}).get("delta_nll_stored"), (int, float))]
    out = {
        "model": MODEL, "n_prompts": len(rows), "categories": sorted({r["category"] for r in rows}),
        "methods": mtable,
        "rho_acc_vs_minus_damage_methods": round(rho_dn, 3),
        "rho_judge_vs_acc_methods": round(rho_judge_acc, 3),
        "per_prompt_rho_acc_vs_damage": {"mean": round(statistics.mean(per_prompt), 3) if per_prompt else None,
                                         "n_scored": len(per_prompt), "values": per_prompt},
        "dnll_probe_vs_stored_max_abs": round(max(abs(a - b) for a, b in dn_probe), 4) if dn_probe else None,
        "baseline_full_kv_acc": mtable.get("full_kv", {}).get("acc"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:1500])
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(probe() if len(sys.argv) > 1 and sys.argv[1] == "probe" else report())
