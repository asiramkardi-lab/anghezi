"""Real benchmark suite: faithful port of old/newSunnet/1-suite_build.py generators (synthetic NIAH
& KV-retrieval with EXACT known evidence) plus guarded real HF loaders covering each corner
(short QA, CoT math, MCQ, code, multi-turn, multi-doc). Each record keeps the original schema:
idx/category/messages/tools/thinking/gold/evidence/meta.

`evaluate_suite` runs the REAL oracle (idea6 leave-one-out) + all policies on suite records with
the evidence-recall validity signal (the oracle must flag the known-needle tokens).
"""
from __future__ import annotations

import json
import random
import statistics
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch

from . import config
from .oracle import SINK, config_max_len, generate_ref, make_units, run_remove
from .policies import attention_h2o_importance, nll_for_policy, policy_name_and_keep

_DATA_DIR = config.RESULTS_DIR.parent / "data"
SUITE_PATH = _DATA_DIR / "test_set.jsonl"
_LEGACY_SUITE_PATH = _DATA_DIR / "suite.jsonl"   # pre-rename fallback (2026-11-02)
if not SUITE_PATH.exists() and _LEGACY_SUITE_PATH.exists():
    SUITE_PATH = _LEGACY_SUITE_PATH
import os as _os
from pathlib import Path as _Path
if _os.environ.get("FUTUREKL_SUITE_PATH"):          # [v2] point to e.g. data/test_set_wide.jsonl
    SUITE_PATH = _Path(_os.environ["FUTUREKL_SUITE_PATH"])
SUITE_MAX_TOKENS = 4096          # oracle safety cap for suite records

CITIES = ["Paris", "Lima", "Oslo", "Cairo", "Seoul", "Quito",
          "Hanoi", "Tunis", "Accra", "Sofia", "Perth", "Minsk"]

FILL = [
    "The grass is green and the sky is blue on a quiet afternoon.",
    "Many people enjoy walking along the river before the sun goes down.",
    "A small bakery on the corner sells fresh bread every single morning.",
    "The train leaves the station at noon and arrives before dinner.",
    "Children often play chess in the park when the weather is warm.",
    "A blue bicycle is parked next to the old stone fountain downtown.",
    "The museum closes early on Mondays except during the summer months.",
    "Coffee beans are roasted and ground before they are brewed slowly.",
    "The library was renovated last year and now has a reading garden.",
    "Birds gather on the wires above the market when it starts to rain.",
]


def U(text: str) -> Dict[str, str]:
    return {"role": "user", "content": text}


def niah(rng: random.Random, target_tokens: int, depth: float) -> dict:
    city = rng.choice(CITIES)
    num = rng.randint(1_000_000, 9_999_999)
    needle = f"The special magic number for {city} is {num}."
    sents = [rng.choice(FILL) for _ in range(max(target_tokens // 14, 4))]
    for c in rng.sample([c for c in CITIES if c != city], 2):
        sents.insert(rng.randrange(len(sents)),
                     f"The special magic number for {c} is {rng.randint(1_000_000, 9_999_999)}.")
    sents.insert(int(depth * len(sents)), needle)
    q = f"What is the special magic number for {city}? Answer with the number only."
    return {"category": "synth_niah",
            "messages": [U(" ".join(sents) + "\n\n" + q)],
            "tools": None, "thinking": False, "gold": str(num),
            "evidence": [needle], "meta": {"target_tokens": target_tokens, "depth": round(depth, 3)}}


def kv_retrieval(rng: random.Random, target_tokens: int) -> dict:
    n = max(target_tokens // 22, 4)
    keys = [f"{rng.getrandbits(48):012x}" for _ in range(n)]
    vals = [f"{rng.getrandbits(48):012x}" for _ in range(n)]
    j = rng.randrange(n)
    body = json.dumps(dict(zip(keys, vals)))
    return {"category": "synth_kv",
            "messages": [U(f'JSON data:\n{body}\n\nExtract the value for the key "{keys[j]}". Answer with the value only.')],
            "tools": None, "thinking": False, "gold": vals[j],
            "evidence": [f'"{keys[j]}": "{vals[j]}"'],
            "meta": {"target_tokens": target_tokens, "pairs": n}}


def synthetic(n: int, rng: random.Random, lengths: List[int]) -> Iterator[dict]:
    for i in range(n):
        L = lengths[i % len(lengths)]
        yield niah(rng, L, rng.random()) if i % 2 == 0 else kv_retrieval(rng, L)


# --------------------------------------------------------------------------- guarded real HF loaders
def _hf(name: str, n: int, rng: random.Random) -> List[dict]:
    from datasets import load_dataset
    recs: List[dict] = []
    if name == "trivia":
        src = load_dataset("mandarjoshi/trivia_qa", "rc", split="validation")
        for r in src.select(rng.sample(range(min(11000, len(src))), n)):
            recs.append({"category": "qa_short", "messages": [U(r["question"])],
                         "tools": None, "thinking": False,
                         "gold": (r["answer"]["value"] or ""), "evidence": [], "meta": {"source": "trivia_qa"}})
    elif name == "gsm8k":
        src = load_dataset("openai/gsm8k", "main", split="test")
        for r in src.select(rng.sample(range(1319), n)):
            recs.append({"category": "math_cot", "messages": [U(r["question"])],
                         "tools": None, "thinking": False, "gold": r["answer"].split("#### ")[-1],
                         "evidence": [], "meta": {"source": "gsm8k"}})
    elif name == "mmlu_pro":
        src = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for r in src.select(rng.sample(range(12032), n)):
            opt = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(r["options"]))
            recs.append({"category": "mcq", "messages": [U(f"{r['question']}\n{opt}")],
                         "tools": None, "thinking": False, "gold": r["answer"],
                         "evidence": [], "meta": {"source": "mmlu_pro"}})
    elif name == "humaneval":
        src = load_dataset("openai_humaneval", split="test")
        for r in src.select(rng.sample(range(164), n)):
            recs.append({"category": "code", "messages": [U(r["prompt"])],
                         "tools": None, "thinking": False, "gold": r.get("canonical_solution", ""),
                         "evidence": [], "meta": {"source": "humaneval"}})
    elif name == "ultrachat":
        src = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
        for r in src.select(rng.sample(range(min(20000, len(src))), n)):
            msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"][:6]]
            recs.append({"category": "multi_turn", "messages": msgs, "tools": None,
                         "thinking": False, "gold": "", "evidence": [], "meta": {"source": "ultrachat"}})
    elif name == "hotpot":
        src = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        for r in src.select(rng.sample(range(7405), n)):
            sup = set(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
            ctx, evid = [], []
            for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
                ctx.append(f"{title}\n" + "".join(sents))
                evid += [sents[i].strip() for i in range(len(sents)) if (title, i) in sup]
            docs = "\n\n".join(ctx)
            recs.append({"category": "qa_multidoc",
                         "messages": [U(f"Answer the question using the documents.\n\n{docs}\n\nQuestion: {r['question']}\nAnswer briefly.")],
                         "tools": None, "thinking": False, "gold": r["answer"],
                         "evidence": evid, "meta": {"source": "hotpot_qa"}})
    else:
        raise ValueError(f"unknown HF loader {name}")
    return recs


HF_LOADERS = ["trivia", "gsm8k", "mmlu_pro", "humaneval", "hotpot", "ultrachat"]


def build_suite(n: int = 100, lengths: Optional[List[int]] = None,
                include_real: bool = True, out_path=SUITE_PATH) -> dict:
    lengths = lengths or [1000, 2000, 4000]
    synthetic_n = n if not include_real else max(n // 2, 10)
    rng = random.Random(20261001)
    records, warnings, counts = [], [], {}
    for i, r in enumerate(synthetic(synthetic_n, rng, lengths)):
        r["idx"] = i
        records.append(r)
    counts["synthetic"] = len(records)
    if include_real:
        for name in HF_LOADERS:
            try:
                n_real = max(n // 12, 3)
                for r in _hf(name, n_real, rng):
                    r["idx"] = len(records)
                    records.append(r)
                counts[name] = n_real
            except Exception as exc:
                warnings.append(f"{name}: skipped ({type(exc).__name__}: {exc})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"out": str(out_path), "records": len(records), "counts": counts,
            "warnings": warnings, "categories": sorted(set(r["category"] for r in records))}


def list_suite(limit: int = 12) -> dict:
    if not SUITE_PATH.exists():
        return {"exists": False, "records": 0, "categories": {}}
    records, cats = [], {}
    with open(SUITE_PATH, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cats[r["category"]] = cats.get(r["category"], 0) + 1
            if i < limit:
                records.append({"idx": r["idx"], "category": r["category"],
                                "gold": r.get("gold"), "has_evidence": bool(r.get("evidence")),
                                "meta": r.get("meta")})
    return {"exists": True, "records": sum(cats.values()), "categories": cats, "sample": records}


@torch.no_grad()
def evaluate_suite(params: dict) -> dict:
    from .engine import ModelManager, _imp_from_diffs

    model_id = params.get("model_id", config.DEFAULT_MODEL)
    model, tok = ModelManager.get(model_id)
    model.to(torch.device(config.DEVICE))
    dev = torch.device(config.DEVICE)

    limit = max(1, min(int(params.get("limit", 4)), 16))
    frac = float(params.get("frac", 0.2))
    m = int(params.get("m", 12))
    batch_tokens = int(params.get("batch_tokens", 24000) or 24000)
    batch = int(params.get("batch", 8) or 8)

    rows, dropped = [], 0
    with open(SUITE_PATH, encoding="utf-8") as fh:
        all_recs = [json.loads(l) for l in fh if l.strip()]
    for rec in all_recs:
        if len(rows) >= limit:
            break
        try:
            pt = _render(rec, tok)
            ids = tok(pt, return_tensors="pt").input_ids.to(dev)
            N = ids.shape[1]
            if N > SUITE_MAX_TOKENS or (N + m + 4) > config_max_len(model.config):
                dropped += 1
                continue
            mm = max(4, min(m, config_max_len(model.config) - N - 4))
            y, m_eff = generate_ref(model, tok, ids, mm)
            _, units = make_units(N, min(N, 2048))   # one unit per token (canonical)
            diffs, _ = run_remove(model, ids, y, units, mm, m_eff, batch_tokens, batch, "kl")
            imp_raw = _imp_from_diffs(diffs, units, N)
            h2o = attention_h2o_importance(model, ids) if N <= 1024 else imp_raw
            keep_oracle = policy_name_and_keep("oracle", imp_raw, h2o, units, N, frac)
            keep_oracle_mask = _idx_to_mask(keep_oracle, N)
            deltas = {}
            for pol in ["oracle", "h2o", "position", "streaming", "random"]:
                kp = policy_name_and_keep(pol, imp_raw, h2o, units, N, frac)
                nll, _ = nll_for_policy(model, ids, y, kp, mm, m_eff)
                deltas[pol] = float(nll)
            pt_len = len(pt)
            rows.append({"idx": rec["idx"], "category": rec["category"],
                         "N": N, "m": mm,
                         "future_kl_sum": round(float(imp_raw.sum()), 4),
                         "mean_importance": round(float(imp_raw.mean()), 4),
                         "oracle_kept_k": int(keep_oracle.size),
                         "deltas": deltas,
                         "evidence_recall": _evidence_recall(tok, pt, pt_len,
                                                             rec.get("evidence", []),
                                                             keep_oracle_mask),
                         "gold_in_prompt": bool(rec.get("gold")) and rec["gold"] in pt})
        except Exception as exc:
            rows.append({"idx": rec.get("idx"), "error": f"{type(exc).__name__}: {exc}"})
            continue

    cats = {}
    for r in rows:
        if "deltas" not in r:
            continue
        c = cats.setdefault(r["category"], {"n": 0, "fk": [], "dn_oracle": [], "dn_h2o": [],
                                            "evid": [], "N": []})
        c["n"] += 1
        c["fk"].append(r["future_kl_sum"])
        c["dn_oracle"].append(r["deltas"]["oracle"])
        c["dn_h2o"].append(r["deltas"]["h2o"])
        if r["evidence_recall"] is not None:
            c["evid"].append(r["evidence_recall"])
        c["N"].append(r["N"])
    table = []
    for c, v in cats.items():
        table.append({"category": c, "n_samples": v["n"],
                      "future_kl_sum_mean": round(statistics.mean(v["fk"]), 4),
                      "oracle_dnll_mean": round(statistics.mean(v["dn_oracle"]), 5),
                      "h2o_dnll_mean": round(statistics.mean(v["dn_h2o"]), 5),
                      "evidence_recall_mean": (round(statistics.mean(v["evid"]), 4) if v["evid"] else None),
                      "mean_N": int(statistics.mean(v["N"]))})
    return {"model_id": model_id, "limit": len(rows), "dropped": dropped,
            "frac": frac, "categories": table, "rows": rows,
            "device": config.DEVICE}


# --------------------------------------------------------------------------- helpers
def _idx_to_mask(idx, N) -> np.ndarray:
    m = np.zeros(N, dtype=bool)
    m[np.asarray(idx, dtype=int)] = True
    return m


def _render(rec: dict, tok) -> str:
    msgs = rec.get("messages") or []
    kwargs = {"add_generation_prompt": True}
    if rec.get("tools"):
        kwargs["tools"] = rec["tools"]
    if rec.get("thinking") and getattr(tok, "chat_template", None):
        kwargs["thinking"] = True
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, **kwargs)
    return "\n".join(m.get("content", "") for m in msgs)


def _evidence_recall(tok, prompt_text: str, pt_len: int, evid: List[str], keep) -> Optional[float]:
    """Mean overlap of each evidence substring's own tokens with the oracle keep-set.
    None when no evidence (nothing to archive) or the substring never occurs."""
    from .engine import _evidence_overlap

    if not evid:
        return None
    try:
        om = tok(prompt_text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    except Exception:
        om = None
    if not om:
        return None
    recall: List[float] = []
    for ev in evid:
        idx = _evidence_overlap(om, ev, prompt_text)
        if not idx:
            continue
        keep_a = np.asarray(keep, dtype=bool)
        recall.append(float(np.mean([keep_a[i] for i in idx if i < len(keep_a)])))
    return round(float(statistics.mean(recall)), 4) if recall else None
