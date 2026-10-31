"""Real dataset store: cache-first rows, Hugging Face metadata, dataset-server preview."""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

import httpx

from . import config
from .models_store import list_cached_datasets

HF_TIMEOUT = 25.0
DSS = "https://datasets-server.huggingface.co"

# Presets shown in the picker (all real HF datasets). metadata: which key is the prompt,
# which is the (optional) continuation and evidence for the "needle" highlight.
PRESETS: Dict[str, Dict] = {
    "GSM8K math":      {"dataset": "openai/gsm8k",  "split": "test", "prompt": "question", "answer": "answer"},
    "MMLU (academic)": {"dataset": "cais/mmlu",     "split": "test", "prompt": "question", "answer": "answer"},
    "OpenBookQA":      {"dataset": "allenai/openbookqa", "split": "test", "prompt": "question_stem", "answer": "answerKey"},
    "HotpotQA":        {"dataset": "hotpot_qa",     "split": "validation", "prompt": "question", "answer": "answer"},
    "Persian QA":      {"dataset": "persiannlp/matin", "split": "train", "prompt": "question", "answer": "answer"},
    "CNN / DailyMail": {"dataset": "abisee/cnn_dailymail", "split": "test", "prompt": "article", "answer": "highlights"},
    "Wikipedia EN":    {"dataset": "wikipedia",     "split": "20220301.en", "prompt": "text", "answer": ""},
}


_hub_meta_cache: Dict[str, Optional[Dict]] = {}


def _hub_dataset(repo_id: str) -> Optional[Dict]:
    if repo_id in _hub_meta_cache:
        return _hub_meta_cache[repo_id]
    try:
        r = httpx.get(f"{config.HF_API_BASE}/api/datasets/{repo_id}", timeout=6.0, follow_redirects=True)
        if r.status_code != 200:
            _hub_meta_cache[repo_id] = None
            return None
        d = r.json()
        meta = {"id": repo_id, "author": d.get("author"), "downloads": d.get("downloads"),
                "description": (d.get("description") or "")[:180]}
        _hub_meta_cache[repo_id] = meta
        return meta
    except Exception:
        _hub_meta_cache[repo_id] = None
        return None


def _row_keys(rows: List[Dict]) -> Tuple[str, str]:
    if not rows:
        return "text", ""
    keys = list(rows[0].keys())
    def first(*pref):
        for p in pref:
            if p in keys:
                return p
        return keys[0]
    return first("question_stem", "question", "prompt", "text", "article", "sentence"), \
           first("answer", "answerKey", "highlights", "output")


def list_datasets() -> List[Dict]:
    cached = list_cached_datasets()
    items = []
    seen = set()
    for label, p in PRESETS.items():
        repo = p["dataset"]
        try:
            meta = _hub_dataset(repo) or {"id": repo}
        except Exception:
            meta = {"id": repo}
        meta.update({"cached": repo in cached, "preset": label, "split": p["split"],
                     "prompt_field": p["prompt"], "answer_field": p["answer"]})
        items.append(meta)
        seen.add(repo)
    for repo in sorted(cached):
        if repo not in seen:
            # cached repos: local metadata only (no HF hub round-trips on a big cache)
            meta = {"id": repo}
            meta.update({"cached": True, "preset": None, "split": "cache",
                         "prompt_field": "", "answer_field": ""})
            items.append(meta)
            seen.add(repo)
    return items


def _load(dataset: str, split: str):
    from datasets import load_dataset
    try:
        return load_dataset(dataset, split=split)
    except ValueError as exc:
        msg = str(exc)
        if "Config name is missing" in msg or "please pick one among" in msg:
            for name in ("all", "default"):
                try:
                    return load_dataset(dataset, name=name, split=split)
                except Exception:
                    continue
        raise exc


def _rows_from_cache(dataset: str, split: str, n: int) -> Optional[List[Dict]]:
    """Try the local HF datasets cache (arrow) first via the `datasets` library."""
    try:
        ds = _load(dataset, split)
        rows = [r for r in ds.select(range(min(n, len(ds))))]
        return [{k: (str(v)[:2000] if not isinstance(v, (dict, list)) else json.dumps(v, ensure_ascii=False)[:2000])
                 for k, v in r.items()} for r in rows]
    except Exception:
        return None


def dataset_preview(dataset: str, split: str = "test", n: int = 5) -> Dict:
    # 1) cache-first
    cached = _rows_from_cache(dataset, split, n)
    if cached is not None:
        prompt_k, ans_k = _row_keys(cached)
        return {"dataset": dataset, "split": split, "from": "cache", "rows": cached[:n],
                "prompt_key": prompt_k, "answer_key": ans_k}

    # 2) dataset-server (network)
    df = f"{dataset}"; fs = split or "train"
    try:
        r = httpx.get(f"{DSS}/rows", params={"dataset": df, "config": df, "split": fs, "offset": 0, "length": n},
                      timeout=HF_TIMEOUT)
        if r.status_code == 200 and r.json().get("rows"):
            rows = [row["row"] for row in r.json()["rows"]]
            rows = [{k: str(v)[:2000] for k, v in row.items()} for row in rows]
            prompt_k, ans_k = _row_keys(rows)
            return {"dataset": dataset, "split": fs, "from": "hub", "rows": rows[:n],
                    "prompt_key": prompt_k, "answer_key": ans_k}
    except Exception:
        pass
    return {"dataset": dataset, "split": fs, "from": "none", "rows": [], "prompt_key": "", "answer_key": ""}


def sample_item_from_dataset(dataset: str, split: str, idx: Optional[int], prompt_field: Optional[str],
                             answer_field: Optional[str]) -> Dict:
    """Load ONE real row and return (text_prompt, text_answer, language)."""
    ds = _load(dataset, split)
    n = len(ds)
    idx = (idx if idx is not None else torch_rng_idx(n))
    row = ds[idx]
    keys = list(row.keys())
    pf = prompt_field or next((k for k in ("question_stem", "question", "prompt", "text", "article") if k in keys), keys[0])
    af = answer_field or (next((k for k in ("answer", "answerKey", "highlights", "output") if k in keys), None))
    text_prompt = str(row[pf])
    text_answer = str(row[af]) if af and row[af] is not None else ""
    lang = "fa" if re.search(r"[\u0600-\u06FF]", text_prompt) else "en"
    return {"dataset": dataset, "split": split, "idx": idx, "n_rows": n,
            "prompt": text_prompt, "answer": text_answer, "language": lang, "fields": keys}


def torch_rng_idx(n: int) -> int:
    try:
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            return int(torch.randint(0, n, (1,)).item())
    except Exception:
        return 0
