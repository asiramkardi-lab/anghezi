"""Real model registry: cached models on disk (cache-first) + Hugging Face Hub metadata."""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import httpx

from . import config

HF_TIMEOUT = 20.0


def _cached_model_ids() -> List[str]:
    """Parse `hub/models--<author>--<name>` cache dirs into `author/name` ids."""
    ids: List[str] = []
    hub = config.HF_HUB_CACHE
    if not hub.exists():
        return ids
    for d in hub.iterdir():
        m = re.match(r"models--(.+?)--(.+)", d.name)
        if m:
            ids.append(f"{m.group(1)}/{m.group(2)}")
    return sorted(ids)


def _local_config(repo_id: str) -> Optional[Dict]:
    """Read config.json straight from the HF cache snapshot (fast, offline)."""
    try:
        author, name = repo_id.split("/", 1)
        base = config.HF_HUB_CACHE / f"models--{author}--{name}" / "snapshots"
        if not base.exists():
            return None
        for rev in base.iterdir():
            cfgf = rev / "config.json"
            if cfgf.exists():
                with open(cfgf) as fh:
                    return json.load(fh)
    except Exception:
        pass
    return None


def _from_local(repo_id: str, cached: bool) -> Optional[Dict]:
    if not cached:
        return None
    cfg = _local_config(repo_id)
    if cfg is None:
        return {"id": repo_id, "cached": True}
    tc = cfg.get("text_config") or cfg
    n_heads = tc.get("num_attention_heads") or tc.get("n_head")
    n_layers = tc.get("num_hidden_layers") or tc.get("n_layer") or tc.get("num_layers")
    n_kv = tc.get("num_key_value_heads")
    hidden = tc.get("hidden_size") or tc.get("n_embd")
    return {
        "id": repo_id,
        "cached": True,
        "source": "cache",
        "architectures": tc.get("architectures") or cfg.get("architectures"),
        "layers": n_layers, "attention_heads": n_heads, "kv_heads": n_kv,
        "hidden": hidden,
        "context": tc.get("max_position_embeddings") or tc.get("n_positions"),
        "params": _estimate_params(n_layers, hidden, tc.get("intermediate_size")),
        "model_type": tc.get("model_type"),
    }


def _from_hub(repo_id: str) -> Optional[Dict]:
    try:
        r = httpx.get(f"{config.HF_API_BASE}/api/models/{repo_id}", timeout=HF_TIMEOUT, follow_redirects=True)
        if r.status_code != 200:
            return None
        d = r.json()
        cfg = d.get("config") or {}
        n_heads = cfg.get("num_attention_heads") or cfg.get("n_head")
        n_layers = cfg.get("num_hidden_layers") or cfg.get("n_layer")
        n_kv = cfg.get("num_key_value_heads")
        hidden = cfg.get("hidden_size") or cfg.get("n_embd")
        return {
            "id": repo_id,
            "author": d.get("author"),
            "downloads": d.get("downloads"),
            "likes": d.get("likes"),
            "pipeline_tag": d.get("pipeline_tag"),
            "params": _estimate_params(n_layers, hidden, cfg.get("intermediate_size")),
            "layers": n_layers, "attention_heads": n_heads, "kv_heads": n_kv,
            "context": cfg.get("max_position_embeddings") or cfg.get("n_positions"),
            "architectures": d.get("config", {}).get("architectures") or d.get("tags"),
        }
    except Exception:
        return None


def _estimate_params(n_layers, hidden, inter) -> Optional[str]:
    try:
        L, H, I = int(n_layers), int(hidden), int(inter or 4 * hidden)
        p = (L * (4 * H * H + 3 * H * I)) / 1e9
        if p > 0.1:
            return f"{p:.2f}B"
    except Exception:
        pass
    return None


def list_models() -> List[Dict]:
    cached = _cached_model_ids()
    want = cached + [m for m in config.POPULAR_MODELS if m not in cached]
    out: List[Dict] = []
    for repo in want:
        local = _from_local(repo, repo in cached)
        if local is not None:
            out.append(local)
            continue
        meta = _from_hub(repo) or {"id": repo}
        meta["cached"] = repo in cached
        out.append(meta)
    return out


def list_cached_datasets() -> List[str]:
    ids: List[str] = []
    hub = config.HF_HUB_CACHE
    if hub.exists():
        for d in hub.iterdir():
            m = re.match(r"datasets--(.+?)--(.+)", d.name)
            if m:
                ids.append(f"{m.group(1)}/{m.group(2)}")
    return sorted(ids)
