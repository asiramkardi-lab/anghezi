"""GPU collectors: they only produce RAW arrays (saved per prompt, resumable). All statistics live in
analysis.py. Needs torch + transformers + the model; NOT runnable on a machine without them."""
from __future__ import annotations

import contextlib
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import common
from .stats_core import SINK


# ------------------------------------------------------------------------------ prompts (no torch)
def select_prompts(n: int, seed: int, categories: Optional[List[str]] = None,
                   suite_path: Optional[str] = None) -> List[dict]:
    """Stratified deterministic selection: round-robin over categories so one synthetic family
    cannot dominate.  Reads the suite jsonl (FUTUREKL_SUITE_PATH or data/test_set.jsonl)."""
    common.ensure_backend_path()
    from app import suite_store
    path = Path(suite_path or suite_store.SUITE_PATH)
    if not path.exists():
        raise FileNotFoundError(f"suite file not found: {path}  (run prepare_data first)")
    by_cat: Dict[str, List[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            it = json.loads(line)
            c = it.get("category", "")
            if categories and c not in categories:
                continue
            by_cat.setdefault(c, []).append(it)
    if not by_cat:
        raise ValueError(f"no suite items (categories={categories})")
    rng = random.Random(seed)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    cats = sorted(by_cat)
    out, i = [], 0
    while len(out) < n and any(by_cat.values()):
        c = cats[i % len(cats)]
        i += 1
        if by_cat[c]:
            it = by_cat[c].pop()
            out.append({"id": f"{c}-{it.get('idx', len(out))}", "category": c,
                        "text": it["messages"][-1]["content"], "gold": it.get("gold", "")})
    return out


# ------------------------------------------------------------------------------ model plumbing
def load_model(model_id: str):
    common.ensure_backend_path()
    from app.runner import ModelManager
    return ModelManager.get(model_id)


@contextlib.contextmanager
def use_cache_mode(mode: str):
    """Temporarily switch what oracle schemes pass as use_cache ('false' | 'unset')."""
    from app import config
    old_kw, old_mode = config.USE_CACHE_KW, config.USE_CACHE_MODE
    config.USE_CACHE_KW = {"use_cache": False} if mode == "false" else {}
    config.USE_CACHE_MODE = mode
    try:
        yield
    finally:
        config.USE_CACHE_KW, config.USE_CACHE_MODE = old_kw, old_mode


def batch_cfg(scale: int = 1):
    from app import config
    return max(1, config.DEFAULT_BATCH_TOKENS // scale), max(1, config.DEFAULT_BATCH // scale)


def prepare(model, tok, item: dict, max_tokens: int, m_req: int, truncate_side: str):
    """Tokenise like verify._item_ids, build the fixed greedy continuation."""
    import torch
    from app import config
    from app.oracle import config_max_len, generate_ref, truncate_ids
    dev = torch.device(config.DEVICE)
    text = item["text"]
    prompt_text = (tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True)
                   if getattr(tok, "chat_template", None) else text)
    ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
    ids = truncate_ids(ids, max_tokens, truncate_side).to(dev)
    N = ids.shape[1]
    if N < 24:
        raise ValueError(f"prompt too short after tokenizing (N={N})")
    m = max(4, min(m_req, config.MAX_M, config_max_len(model.config) - N - 4))
    y, m_eff = generate_ref(model, tok, ids, m)
    return {"ids": ids, "N": N, "m": m, "y": y, "m_eff": m_eff}


def eos_m_eff(model, tok, y) -> int:
    eos_cfg = model.generation_config.eos_token_id
    eos = set(eos_cfg if isinstance(eos_cfg, (list, tuple)) else [eos_cfg]) | {tok.eos_token_id}
    for j, t in enumerate(y[0].tolist()):
        if t in eos:
            return j + 1
    return y.shape[1]


# ------------------------------------------------------------------------------ X1 noise floor
def collect_x1(model_id, items, max_tokens, m_req, truncate_side, raw_dir, try_sdpa=True):
    import torch
    from app.oracle import make_units, run_remove
    model, tok = load_model(model_id)
    base_mode = __import__("app.config", fromlist=["x"]).USE_CACHE_MODE
    flip_mode = "unset" if base_mode == "false" else "false"
    for it in items:
        key = it["id"].replace("/", "_")
        if common.raw_exists(raw_dir, key):
            continue
        try:
            def one(scale):
                p = prepare(model, tok, it, max_tokens, m_req, truncate_side)
                units = make_units(p["N"], 0)[1]
                bt, bb = batch_cfg(scale)

                def D(max_batch=None):
                    d, _ = run_remove(model, p["ids"], p["y"], units, p["m"], p["m_eff"], bt,
                                      max_batch or bb, "kl")
                    return np.asarray(d, np.float32)
                arrays = {"D__base": D(), "D__repeat": D(), "D__batch1": D(1)}
                with use_cache_mode(flip_mode):
                    arrays["D__cache_flip"] = D()
                if try_sdpa:
                    try:
                        model.set_attn_implementation("sdpa")
                        arrays["D__sdpa"] = D()
                    except Exception:
                        pass
                    finally:
                        try:
                            model.set_attn_implementation("eager")
                        except Exception:
                            pass
                return p, arrays
            p, arrays = common.with_oom_retry(one)
            common.save_raw(raw_dir, key, arrays, {"id": it["id"], "category": it["category"], "N": p["N"],
                                                   "m_eff": p["m_eff"], "base_use_cache": base_mode,
                                                   "flip_use_cache": flip_mode})
        except Exception as e:                      # noqa: BLE001
            common.log_error("x1", it["id"], e)
        finally:
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------ X2 position control (+X7)
def collect_x2(model_id, items, max_tokens, m_req, truncate_side, raw_dir, n_repl=3, seed=0):
    import torch
    from app.oracle import make_units, run_remove, run_swap
    from app.policies import attention_h2o_importance
    model, tok = load_model(model_id)
    for it in items:
        key = it["id"].replace("/", "_")
        if common.raw_exists(raw_dir, key):
            continue
        try:
            def one(scale):
                p = prepare(model, tok, it, max_tokens, m_req, truncate_side)
                N, ids = p["N"], p["ids"]
                units = make_units(N, 0)[1]
                bt, bb = batch_cfg(scale)
                rem, _ = run_remove(model, ids, p["y"], units, p["m"], p["m_eff"], bt, bb, "kl")
                cand = torch.unique(ids[0, SINK:]).tolist()
                rng = random.Random(seed + N)
                repl = rng.sample(cand, min(n_repl, len(cand)))
                swp, _ = run_swap(model, ids, p["y"], units, p["m"], p["m_eff"], bt, bb, "kl", repl)
                h2o = None
                if N <= 768:
                    try:
                        h2o = np.asarray(attention_h2o_importance(model, ids), np.float32)
                    except Exception:
                        h2o = None
                return p, np.asarray(rem, np.float32), np.asarray(swp, np.float32), h2o, repl
            p, rem, swp, h2o, repl = common.with_oom_retry(one)
            arrays = {"remove_D": rem, "swap_D": swp}
            if h2o is not None:
                arrays["h2o"] = h2o
            common.save_raw(raw_dir, key, arrays, {"id": it["id"], "category": it["category"], "N": p["N"],
                                                   "m_eff": p["m_eff"], "repl_ids": repl})
        except Exception as e:                      # noqa: BLE001
            common.log_error("x2", it["id"], e)
        finally:
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------ X6 remove vs evict vs zero
def collect_x6(model_id, items, max_tokens, m_req, truncate_side, raw_dir, fraction=0.2):
    import torch
    from app.oracle import make_units, run_evict, run_remove, run_zero
    from app.policies import nll_for_policy
    model, tok = load_model(model_id)
    for it in items:
        key = it["id"].replace("/", "_")
        if common.raw_exists(raw_dir, key):
            continue
        try:
            def one(scale):
                p = prepare(model, tok, it, max_tokens, m_req, truncate_side)
                N, ids, y, m, m_eff = p["N"], p["ids"], p["y"], p["m"], p["m_eff"]
                units = make_units(N, 0)[1]
                bt, bb = batch_cfg(scale)
                Ds = {}
                for nm, fn in (("remove", run_remove), ("evict", run_evict), ("zero", run_zero)):
                    d, _ = fn(model, ids, y, units, m, m_eff, bt, bb, "kl")
                    Ds[nm] = np.asarray(d, np.float32)
                # sanity probes (ΔNLL of removing top/random/bottom by each imp) under EVICTION semantics
                all_idx = np.arange(N)
                nll_ref, _ = nll_for_policy(model, ids, y, all_idx, m, m_eff)
                cand = np.arange(SINK, N)
                k = max(1, int(round(fraction * N)))
                rng = np.random.default_rng(0)
                rnd = cand[rng.permutation(len(cand))[:k]]
                san = {}
                for nm, D in Ds.items():
                    imp = D.sum(1)[:N]
                    order = np.argsort(-imp[cand])
                    row = {}
                    for pn, rem_idx in (("top", cand[order[:k]]), ("random", rnd), ("bottom", cand[order[-k:]])):
                        keep = np.setdiff1d(all_idx, rem_idx, assume_unique=True)
                        nll, _ = nll_for_policy(model, ids, y, keep, m, m_eff)
                        row[pn] = float(nll - nll_ref)
                    san[nm] = row
                return p, Ds, san
            p, Ds, san = common.with_oom_retry(one)
            common.save_raw(raw_dir, key, {f"D__{k}": v for k, v in Ds.items()},
                            {"id": it["id"], "category": it["category"], "N": p["N"], "m_eff": p["m_eff"],
                             "sanity": san})
        except Exception as e:                      # noqa: BLE001
            common.log_error("x6", it["id"], e)
        finally:
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------ X9 stability audit
def collect_x9(model_id, items, max_tokens, m_req, truncate_side, raw_dir):
    import torch
    from app.verify import _oracle_imp
    from .stats_core import norm_edit
    model, tok = load_model(model_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for it in items:
        key = it["id"].replace("/", "_")
        if common.raw_exists(raw_dir, key):
            continue
        try:
            def one(scale):
                p = prepare(model, tok, it, max_tokens, m_req, truncate_side)
                N, ids, m = p["N"], p["ids"], p["m"]
                ones = torch.ones_like(ids)
                variants = {"greedy": (p["y"][:, :], p["m_eff"])}

                def sampled(T, seed):
                    torch.manual_seed(seed)
                    out = model.generate(ids, attention_mask=ones, max_new_tokens=m, do_sample=True,
                                         temperature=T, top_k=0, top_p=1.0, pad_token_id=pad)
                    y = out[:, N:]
                    return y, eos_m_eff(model, tok, y)
                for nm, (T, sd) in {"sampled_t0.8_s1": (0.8, 1), "sampled_t0.8_s2": (0.8, 2),
                                    "sampled_t1.2_s1": (1.2, 1)}.items():
                    variants[nm] = sampled(T, sd)
                # forced divergence: replace the greedy first token by the runner-up, continue greedily
                with torch.no_grad():
                    lg = model(ids).logits[0, -1].float()
                alt = lg.topk(2).indices[1].view(1, 1)
                ids2 = torch.cat([ids, alt], 1)
                out = model.generate(ids2, attention_mask=torch.ones_like(ids2), max_new_tokens=max(1, m - 1),
                                     do_sample=False, num_beams=1, pad_token_id=pad)
                yf = torch.cat([alt, out[:, ids2.shape[1]:]], 1)
                variants["forced_alt_first"] = (yf, eos_m_eff(model, tok, yf))
                g_tokens = variants["greedy"][0][0, :variants["greedy"][1]].tolist()
                bt, bb = batch_cfg(scale)
                arrays, meta_v = {}, {}
                for nm, (y, me) in variants.items():
                    mm = y.shape[1]
                    imp = _oracle_imp(model, ids, y, mm, min(me, mm))
                    arrays[f"imp__{nm}"] = np.asarray(imp, np.float32)
                    toks = y[0, :me].tolist()
                    meta_v[nm] = {"m_eff": int(me), "edit": 0.0 if nm == "greedy" else float(norm_edit(g_tokens, toks))}
                return p, arrays, meta_v
            p, arrays, meta_v = common.with_oom_retry(one)
            common.save_raw(raw_dir, key, arrays, {"id": it["id"], "category": it["category"], "N": p["N"],
                                                   "variants": meta_v})
        except Exception as e:                      # noqa: BLE001
            common.log_error("x9", it["id"], e)
        finally:
            torch.cuda.empty_cache()
