"""Build a fully citable dataset manifest for the proposal-evaluation battery.

For every item used (or usable) by the battery we record:
  - suite file + line idx + category + gold + sha256 of the prompt
  - upstream HF dataset, config, split, and the EXACT upstream row index
    (recovered by matching the rendered prompt against the cached dataset)
  - for synthetic items: the generator parameters stored in meta
  - which battery jobs sample the item (deterministic replay of each job seed)

Outputs: proposal_eval/dataset_manifest.json (+ prints a summary).
Run with the backend venv interpreter; datasets are read from the local HF cache.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

import sys

BASE = Path("/home/arahnema/sources/dr/futurekl")
SUITE_NEW = BASE / "data" / "test_set.jsonl"
SUITE_OLD = Path("/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/suite.jsonl")
OUT = BASE / "proposal_eval" / "dataset_manifest.json"
if len(sys.argv) > 2:                       # argv: <suite.jsonl> <out.json>
    SUITE_NEW, OUT = Path(sys.argv[1]), Path(sys.argv[2])

HF = {
    "trivia_qa": ("mandarjoshi/trivia_qa", "rc", "validation"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "test"),
    "hotpot_qa": ("hotpotqa/hotpot_qa", "distractor", "validation"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", None, "test_sft"),
}

CITATIONS = {
    "trivia_qa": "Joshi et al., TriviaQA: A Large Scale Distantly Supervised Challenge Dataset, EMNLP 2017. HF: mandarjoshi/trivia_qa (rc/validation)",
    "gsm8k": "Cobbe et al., Training Verifiers to Solve Math Word Problems, arXiv:2110.14168. HF: openai/gsm8k (main/test)",
    "mmlu_pro": "Wang et al., MMLU-Pro: A More Robust and Multi-Domain Benchmark for LLM Evaluation, NeurIPS 2024 D&B. HF: TIGER-Lab/MMLU-Pro (test)",
    "hotpot_qa": "Yang et al., HotpotQA: A Dataset for Diverse, Explainable Multi-hop QA, EMNLP 2018. HF: hotpotqa/hotpot_qa (distractor/validation)",
    "ultrachat": "Ding et al., UltraChat: The Automatic Data Pipeline for Large-scale Chat-Based Language Models, EMNLP 2023. HF: HuggingFaceH4/ultrachat_200k (test_sft)",
    "openbookqa": "Mihaylov et al., SUITE: A Socratic Style Reading Comprehension Dataset with Answers, EMNLP 2018. HF: allenai/openbookqa (main/test) — job C/E raw row",
    "synth_niah": "Needle-in-a-Haystack protocol (Kamradt needle benchmark; cf. RULER, NVIDIA arXiv:2404.06654): synthetic long context with embedded fact; ground truth = planted needle, fully controlled.",
    "synth_kv": "Synthetic key-value recall set (cf. 'LLM needs context learning' KV-retrieval tasks): planted key->value pairs in filler text; ground truth = planted values.",
}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def first_msg(it: dict) -> str:
    m = it.get("messages") or []
    return m[0]["content"] if m else ""


def load_rows(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def index_real(name: str):
    """Return {rendered_prompt_sha: upstream_row_index} for one HF dataset (cache only)."""
    from datasets import load_dataset
    repo, cfg, split = HF[name]
    src = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    idx = {}
    for i, r in enumerate(src):
        if name == "trivia_qa":
            key = r["question"]
        elif name == "gsm8k":
            key = r["question"]
        elif name == "mmlu_pro":
            opt = "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(r["options"]))
            key = f"{r['question']}\n{opt}"
        elif name == "hotpot_qa":
            ctx = [f"{t}\n" + "".join(s) for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
            docs = "\n\n".join(ctx)
            key = f"Answer the question using the documents.\n\n{docs}\n\nQuestion: {r['question']}\nAnswer briefly."
        elif name == "ultrachat":
            key = json.dumps([{"role": m["role"], "content": m["content"]} for m in r["messages"][:6]], ensure_ascii=False, sort_keys=True)
        else:
            raise ValueError(name)
        idx[sha(key if isinstance(key, str) else str(key))] = i
    return idx


def main() -> None:
    new_rows = load_rows(SUITE_NEW)
    old_rows = load_rows(SUITE_OLD)
    wide = len(sys.argv) > 2

    # --- job sampling replay (mirrors backend code exactly) ---
    used_new = {}
    if wide:
        # Wave-2 F-jobs: per-category sanity, n=36 for real cats (category size 36
        # -> ALL items; RandomState.choice(N,N) is a permutation), n=72 for synth.
        from collections import Counter
        cnt = Counter(it["category"] for it in new_rows)
        for it in new_rows:
            c = cnt[it["category"]]
            n = 72 if it["category"].startswith("synth") else 36
            used_new[it["idx"]] = [f"W2 sanity cat={it['category']} (seed7,n={n},cat size {c})"]
    else:
        a_items = [new_rows[int(i)] for i in np.random.RandomState(42).choice(len(new_rows), 38, replace=False)]
        b12 = [new_rows[int(i)] for i in np.random.RandomState(11).choice(len(new_rows), 12, replace=False)]
        b8 = [new_rows[int(i)] for i in np.random.RandomState(11).choice(len(new_rows), 8, replace=False)]
        for tag, lst in (("A1-A4 sanity (seed42,n38)", a_items), ("B1 paperbench (seed11,n12)", b12), ("B2-B3 paperbench (seed11,n8)", b8)):
            for it in lst:
                used_new.setdefault(it["idx"], []).append(tag)

    # D lane: synth candidates in old-suite order, default_rng(0).permutation[:6]
    synth_old = [r for r in old_rows if r["category"].startswith("synth_")]
    perm = np.random.default_rng(0).permutation(len(synth_old))
    d_items = [synth_old[int(i)] for i in perm[:6]]

    # --- upstream row matching for real items in the NEW suite ---
    need = sorted({(r.get("meta") or {}).get("source") for r in new_rows if not r["category"].startswith("synth")})
    caches = {}
    for s in need:
        print(f"indexing upstream {s} ...", flush=True)
        caches[s] = index_real(s)

    def upstream(r):
        src = (r.get("meta") or {}).get("source")
        if not src or src not in caches:
            return None
        key = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True) if src == "ultrachat" else first_msg(r)
        row = caches[src].get(sha(key))
        if row is None:
            return {"matched": False}
        repo, cfg, split = HF[src]
        return {"matched": True, "hf_dataset": repo, "config": cfg, "split": split, "upstream_row": row}

    manifest = {
        "generated_utc": "auto",
        "suite_new": {"path": str(SUITE_NEW), "n_items": len(new_rows),
                      "categories": sorted({r["category"] for r in new_rows})},
        "suite_old": {"path": str(SUITE_OLD), "n_items": len(old_rows),
                      "categories": sorted({r["category"] for r in old_rows})},
        "citations": CITATIONS,
        "extra_sources": {
            "job_C_mismatch": "allenai/openbookqa main/test row_idx=7 (raw dataset row, cited by split+index)",
            "job_E_insights": "allenai/openbookqa main/test row_idx=7",
            "job_E1_flow": "handcrafted repeated-sentence prompt with planted needle 'Canberra' (documented verbatim in driver.py)",
        },
        "items_new": [],
        "d_lane_items": [],
    }
    for r in new_rows:
        e = {
            "idx": r["idx"], "category": r["category"],
            "prompt_sha16": sha(first_msg(r)), "gold": str(r.get("gold"))[:60],
            "upstream": upstream(r), "meta": r.get("meta"),
            "used_by": used_new.get(r["idx"], []),
        }
        manifest["items_new"].append(e)
    for j, r in enumerate(d_items):
        manifest["d_lane_items"].append({
            "d_slot": j, "old_suite_idx": r.get("idx"), "category": r["category"],
            "prompt_sha16": sha(first_msg(r)), "meta": r.get("meta"),
            "used_by": ["D1 stability (gemma-it)", "D2 cross-model pt<->it"],
        })

    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n_ok = sum(1 for e in manifest["items_new"] if (e["upstream"] or {}).get("matched"))
    n_real = sum(1 for e in manifest["items_new"] if not e["category"].startswith("synth"))
    print(f"manifest -> {OUT}")
    print(f"real items matched to upstream rows: {n_ok}/{n_real}")
    for e in manifest["items_new"]:
        if not e["category"].startswith("synth") and not (e["upstream"] or {}).get("matched"):
            print("  UNMATCHED idx", e["idx"], e["category"], e["prompt_sha16"])
    print("D lane 6 items:", [(d["category"], d["old_suite_idx"]) for d in manifest["d_lane_items"]])


if __name__ == "__main__":
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HOME", "/home/arahnema/.cache/huggingface")
    main()
