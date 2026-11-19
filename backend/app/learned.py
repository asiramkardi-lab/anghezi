"""Learned importance scorers: distil the Future-KL oracle into cheap per-token models.

The oracle (leave-one-out Future-KL dNLL under physical token removal, ``oracle.run_remove``
— not KV-cache eviction; پیوست الف item 26) is the TEACHER; this module
builds a ladder of learned STUDENTS, from simplest to most complex, all predicting the same
per-token importance number from real measured features (features.token_features):

    attn          - no training: raw received-attention (H2O signal)          [baseline]
    position      - no training: recency (+normalised position; later = more important) [baseline]
    linear        - Ridge regression on the standardised feature vector
    poly2         - Ridge on degree-2 polynomial features
    gbm           - histogram gradient-boosted trees (HistGradientBoosting)
    mlp           - 2-layer perceptron (torch)
    gru           - bidirectional GRU over the per-token feature sequence (torch)
    transformer   - small positional transformer encoder over the sequence (torch)

Every model is evaluated on HELD-OUT prompts (split by prompt, never by token) with
per-sample Spearman/Kendall vs the oracle and top-k agreement (recall@k) with the oracle's
kept set - the same yardstick used against the 22 kv_bench baselines.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_log = logging.getLogger(__name__)

from . import config
from . import datasets_store as ds_store
from . import suite_store

# --------------------------------------------------------------------------- paths
_BACKEND_DIR = Path(__file__).resolve().parent.parent
LEARNED_DIR = _BACKEND_DIR / "artifacts" / "learned"
DATASETS_DIR = LEARNED_DIR / "datasets"
MODELS_DIR = LEARNED_DIR / "models"
for _d in (DATASETS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# The lean canonical feature set used by every student model (cross-layer aggregated).
LEAN_FEATURES = [
    "attn/h2o", "attn/recv_all", "attn/win", "attn/ent", "attn/head_var",
    "norm/v_mean", "norm/k_mean",
    "pos/rel", "pos/is_sink",
    "lex/word_start", "lex/punct", "lex/digit", "lex/count",
    "model/surprisal", "model/pred_ent", "model/cos_last",
]

# The model ladder, ordered simple -> complex (name, kind, fa-label, en-label, complexity)
LADDER = [
    {"name": "attn",        "kind": "builtin",     "fa": "توجه خام (H2O)",            "en": "Raw attention (H2O)",        "params": 0},
    {"name": "position",    "kind": "builtin",     "fa": "موقعیت (تازگی)",            "en": "Position (recency)",         "params": 0},
    {"name": "linear",      "kind": "sklearn",     "fa": "رگرسیون خطی",               "en": "Linear (Ridge)",             "params": 17},
    {"name": "poly2",       "kind": "sklearn",     "fa": "رگرسیون چندجمله‌ای درجه ۲", "en": "Polynomial ridge (deg 2)",   "params": 153},
    {"name": "gbm",         "kind": "sklearn",     "fa": "درخت boosted (GBM)",        "en": "Gradient-boosted trees",     "params": -1},
    {"name": "mlp",         "kind": "torch",       "fa": "شبکه پرسپترون (MLP)",       "en": "MLP 2-layer",                "params": 5441},
    {"name": "gru",         "kind": "torch-seq",   "fa": "شبکه بازگشتی (Bi-GRU)",     "en": "Bidirectional GRU",          "params": 20001},
    {"name": "transformer", "kind": "torch-seq",   "fa": "ترنسفورمر کوچک",            "en": "Small transformer encoder",  "params": 60000},
]
LADDER_NAMES = [m["name"] for m in LADDER]

# --------------------------------------------------------------------------- helpers
def _dataset_meta_path(ds_id: str) -> Path:
    return DATASETS_DIR / ds_id / "dataset.json"

def _dataset_npz_path(ds_id: str) -> Path:
    return DATASETS_DIR / ds_id / "data.npz"

def load_dataset_meta(ds_id: str) -> dict:
    p = _dataset_meta_path(ds_id)
    if not p.exists():
        raise ValueError(f"unknown dataset '{ds_id}'")
    return json.loads(p.read_text(encoding="utf-8"))

def load_dataset_arrays(ds_id: str) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Return (X_list, y_list, tokens_list) of the dataset's lean feature matrix + oracle target."""
    z = np.load(_dataset_npz_path(ds_id), allow_pickle=False)
    n = int(z["n_items"])
    Xs = [z[f"x{i}"] for i in range(n)]
    ys = [z[f"y{i}"] for i in range(n)]
    toks = [z[f"t{i}"].tolist() for i in range(n)]
    return Xs, ys, toks

def _split_items(n: int, seed: int, train_frac: float = 0.6, val_frac: float = 0.2) -> Dict[str, List[int]]:
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    n_tr = max(1, int(round(n * train_frac)))
    n_va = max(1, int(round(n * val_frac))) if n >= 4 else 0
    return {"train": sorted(order[:n_tr].tolist()),
            "val": sorted(order[n_tr:n_tr + n_va].tolist()),
            "holdout": sorted(order[n_tr + n_va:].tolist())}

# --------------------------------------------------------------------------- dataset builder (GPU)
def run_build_dataset(params: dict) -> dict:
    """Job fn: sample prompts, measure REAL features + REAL oracle labels, persist npz."""
    import torch
    from .features import token_features
    from .oracle import (config_max_len, generate_ref, make_units, run_remove, truncate_ids)
    from .runner import ModelManager

    model_id = params.get("model_id") or config.DEFAULT_MODEL
    source = params.get("source", "suite")          # suite | dataset
    n_items = int(params.get("n_items", 8))
    m_req = int(params.get("m", 32))
    max_units = int(params.get("max_units", 24))
    max_tokens = int(params.get("max_tokens", 512))
    seed = int(params.get("seed", 1234))
    truncate_side = str(params.get("truncate_side") or config.TRUNCATE_SIDE)   # [v2] left | right
    dataset_id = params.get("dataset", "allenai/openbookqa")
    split_name = params.get("split", "test")
    dataset = params.get("dataset_id") or uuid.uuid4().hex[:10]

    model, tok = ModelManager.get(model_id)
    dev = torch.device(config.DEVICE)

    # ---- gather prompts
    prompts: List[dict] = []
    if source == "suite":
        import json as _json
        items = []
        with open(suite_store.SUITE_PATH, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(_json.loads(line))
        if not items:
            raise ValueError(f"suite file is empty/missing: {suite_store.SUITE_PATH}")
        rng = np.random.RandomState(seed)
        idxs = rng.choice(len(items), size=min(n_items, len(items)), replace=False)
        for i in idxs:
            it = items[int(i)]
            prompts.append({"kind": "suite", "category": it.get("category", ""),
                            "idx": int(it.get("idx", i)),
                            "text": it["messages"][-1]["content"]})
    else:
        base = int(params.get("row_start", 0))
        for i in range(n_items):
            try:
                s = ds_store.sample_item_from_dataset(dataset_id, split_name, base + i, None, None)
            except Exception:
                continue
            prompts.append({"kind": "dataset", "category": dataset_id, "idx": base + i,
                            "text": s["prompt"], "answer": s.get("answer", "")})
    if not prompts:
        raise ValueError("no prompts could be loaded for the dataset build")

    cfg_max = config_max_len(model.config)
    Xs, ys, tok_lists, meta_items = [], [], [], []
    for k, pr in enumerate(prompts):
        try:
            prompt_text = tok.apply_chat_template(
                [{"role": "user", "content": pr["text"]}], tokenize=False,
                add_generation_prompt=True) if getattr(tok, "chat_template", None) else pr["text"]
            ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids
            ids = truncate_ids(ids, max_tokens, truncate_side).to(dev)   # [v2] side is explicit now
            N = ids.shape[1]
            if N < 24:
                raise ValueError(f"prompt too short after tokenizing (N={N})")
            m = max(4, min(m_req, config.MAX_M, cfg_max - N - 4))
            # teacher (canonical Idea-6): reference continuation + per-token physical
            # removal P^(-i)||Y, label imp(t_i) = SUM_k KL(p_k || q_{i,k})
            y_ref, m_eff = generate_ref(model, tok, ids, m)
            block, units = make_units(N, max_units)   # always one unit per token now
            diffs, _fw = run_remove(model, ids, y_ref, units, m, m_eff,
                                    config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH, "kl")
            imp = np.zeros(N, dtype=np.float64)
            for u, (s, e) in enumerate(units):
                imp[s:e] += float(np.asarray(diffs)[u].sum()) / (e - s)
            # student inputs: real measured per-token features
            X, _H, names, _out, _L, _nl = token_features(model, tok, ids)
            col = {n: i for i, n in enumerate(names)}
            missing = [f for f in LEAN_FEATURES if f not in col]
            if missing:
                raise ValueError(f"features missing: {missing}")
            Xl = X[:, [col[f] for f in LEAN_FEATURES]].astype(np.float32)
            toks = tok.convert_ids_to_tokens(ids[0].tolist())
            Xs.append(Xl)
            ys.append(imp.astype(np.float32))
            tok_lists.append(np.array(toks, dtype="U32"))
            meta_items.append({**{kk: pr.get(kk) for kk in ("kind", "category", "idx")},
                               "N": int(N), "m": int(m_eff),
                               "text_head": pr["text"][:140].replace("\n", " ")})
        except Exception as e:
            _log.exception("learned dataset build failed for item %s", pr.get("idx"))
            meta_items.append({**{kk: pr.get(kk) for kk in ("kind", "category", "idx")},
                               "error": f"{type(e).__name__}: {e}"})
        finally:
            torch.cuda.empty_cache()

    # meta_items may include errors interleaved; rebuild aligned lists
    items_final, skipped, Xs2, ys2, tk2 = [], [], [], [], []
    mi = 0
    for it in meta_items:
        if "error" in it:
            skipped.append(it)                 # [v2] kept apart: items[i] <-> arrays x{i}/y{i}
        else:
            j = mi
            if j < len(Xs):
                items_final.append(it)
                Xs2.append(Xs[j]); ys2.append(ys[j]); tk2.append(tok_lists[j])
                mi += 1
    if not Xs2:
        raise ValueError("every sample failed; see dataset meta for errors")

    n = len(Xs2)
    out_dir = DATASETS_DIR / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    save = {"n_items": np.array(n)}
    for i in range(n):
        save[f"x{i}"] = Xs2[i]
        save[f"y{i}"] = ys2[i]
        save[f"t{i}"] = tk2[i]
    np.savez_compressed(out_dir / "data.npz", **save)
    meta = {"id": dataset, "created": time.time(), "model_id": model_id, "source": source,
            "params": {k: params.get(k) for k in
                       ("n_items", "m", "max_units", "max_tokens", "seed", "dataset", "split")},
            "truncate_side": truncate_side, "use_cache_mode": config.USE_CACHE_MODE,
            "schema": 2,
            "feature_names": LEAN_FEATURES,
            "items": items_final,            # aligned with x{i}/y{i}
            "skipped": skipped,              # failed items (e.g. too short)
            "split": _split_items(n, seed)}
    _dataset_meta_path(dataset).write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    return {"dataset_id": dataset, "n_samples": n,
            "n_tokens": int(sum(x.shape[0] for x in Xs2)),
            "split": meta["split"], "errors": skipped}

# --------------------------------------------------------------------------- target transform
def _target_transform(ys: List[np.ndarray], train_idx: List[int]) -> dict:
    """log-scale the oracle dNLL then standardise with TRAIN stats (monotone -> ranking safe)."""
    allv = np.concatenate([ys[i] for i in train_idx])
    scale = float(np.median(allv[allv > 0])) if (allv > 0).any() else 1.0
    t = [np.log1p(np.clip(y, 0, None) / scale).astype(np.float32) for y in ys]
    cat = np.concatenate([t[i] for i in train_idx])
    mu, sd = float(cat.mean()), float(cat.std() + 1e-9)
    return {"scale": scale, "mu": mu, "sd": sd}

def _apply_target(t_stats: dict, y: np.ndarray) -> np.ndarray:
    return (np.log1p(np.clip(y, 0, None) / t_stats["scale"]) - t_stats["mu"]) / t_stats["sd"]

def _fit_features(Xs: List[np.ndarray], train_idx: List[int]) -> dict:
    cat = np.concatenate([Xs[i] for i in train_idx])
    mu = cat.mean(0)
    sd = cat.std(0) + 1e-9
    return {"mu": mu.tolist(), "sd": sd.tolist()}

def _std_one(f_stats: dict, X: np.ndarray) -> np.ndarray:
    return (X - np.asarray(f_stats["mu"], dtype=np.float32)) / np.asarray(f_stats["sd"], dtype=np.float32)

# --------------------------------------------------------------------------- metrics
def _rank_metrics(y: np.ndarray, s: np.ndarray, frac: float, sink: int = 4) -> dict:
    from scipy.stats import spearmanr, kendalltau
    idx = np.arange(sink, len(y))
    yy, ss = y[idx], s[idx]
    out = {"spearman": None, "kendall": None, "recall_at_k": None}
    if len(yy) > 6 and yy.std() > 0 and ss.std() > 0:
        r = spearmanr(yy, ss).statistic
        t = kendalltau(yy, ss).statistic
        out["spearman"] = round(float(r), 4) if np.isfinite(r) else None
        out["kendall"] = round(float(t), 4) if np.isfinite(t) else None
        # [v2 fix] same rule as oracle.k_budget (round, on the FULL length N) - was int(frac*(N-sink)).
        k = min(max(1, int(round(frac * len(y)))), max(len(y) - sink, 1))
        top_y = set(np.argsort(-yy)[:k].tolist())
        top_s = set(np.argsort(-ss)[:k].tolist())
        out["recall_at_k"] = round(len(top_y & top_s) / k, 4)
    return out

def _agg(per_sample: List[dict]) -> dict:
    agg = {}
    for key in ("spearman", "kendall", "recall_at_k"):
        vals = [p[key] for p in per_sample if p.get(key) is not None]
        agg[key] = round(float(np.mean(vals)), 4) if vals else None
    agg["n"] = len(per_sample)
    return agg

# --------------------------------------------------------------------------- torch students
def _torch_models(dim: int):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, x):                       # x: (B,T,F)
            return self.net(x).squeeze(-1)

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(dim, 48, 1, batch_first=True, bidirectional=True)
            self.head = nn.Linear(96, 1)

        def forward(self, x):
            o, _ = self.gru(x)
            return self.head(o).squeeze(-1)

    class TransformerNet(nn.Module):
        def __init__(self):
            super().__init__()
            d = 64
            self.inp = nn.Linear(dim, d)
            self.pos = nn.Parameter(torch.randn(1, 1024, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, 4, 128, batch_first=True,
                                             norm_first=True, dropout=0.1)
            self.enc = nn.TransformerEncoder(enc, 2)
            self.head = nn.Linear(d, 1)

        def forward(self, x, pad_mask=None):        # pad_mask: (B,T) True = ignore
            T = x.shape[1]
            o = self.enc(self.inp(x) + self.pos[:, :T], src_key_padding_mask=pad_mask)
            return self.head(o).squeeze(-1)

    return MLP, GRUNet, TransformerNet

def _train_torch(kind: str, name: str, Xs, ts, f_stats, splits, epochs, lr, seed):
    """Train one sequence/pointwise torch student; returns (state_dict bytes name, per-split metrics)."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    MLP, GRUNet, TransformerNet = _torch_models(len(LEAN_FEATURES))
    cls = {"mlp": MLP, "gru": GRUNet, "transformer": TransformerNet}[kind]
    net = cls().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.MSELoss()

    Xstd = [_std_one(f_stats, X) for X in Xs]
    Xt = [torch.tensor(X, dtype=torch.float32, device=dev) for X in Xstd]
    Tt = [torch.tensor(t, dtype=torch.float32, device=dev) for t in ts]

    def forward(i):
        if kind == "transformer":
            return net(Xt[i][None]) [0]
        return net(Xt[i][None])[0]

    best_val, best_state, best_epoch = float("inf"), None, 0
    patience, bad = 10, 0
    train_idx = splits["train"] if splits["train"] else splits["val"]
    val_idx = splits["val"] or splits["holdout"]
    for ep in range(epochs):
        net.train()
        order = np.random.permutation(train_idx)
        tot = 0.0
        for i in order:
            opt.zero_grad()
            pred = forward(i)
            loss = lossf(pred, Tt[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        net.eval()
        with torch.no_grad():
            vloss = float(np.mean([float(lossf(forward(i), Tt[i]).item()) for i in val_idx]))
        if vloss < best_val - 1e-5:
            best_val, best_epoch, bad = vloss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        preds = []
        net.eval()
        for i in range(len(Xs)):
            preds.append(forward(i).cpu().numpy())
    return net, best_state, {"best_val_loss": round(best_val, 5), "best_epoch": best_epoch,
                             "params": int(sum(p.numel() for p in net.parameters()))}, preds

# --------------------------------------------------------------------------- training job
def run_train(params: dict) -> dict:
    """Job fn: fit selected ladder models on a dataset; persist cards + artifacts."""
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingRegressor

    ds_id = params["dataset_id"]
    meta = load_dataset_meta(ds_id)
    Xs, ys, _toks = load_dataset_arrays(ds_id)
    splits = meta["split"]
    train_idx = splits["train"]
    # If the dataset is tiny (demo), train on train+val and evaluate only on holdout.
    fit_idx = train_idx if len(train_idx) >= 4 else sorted(set(train_idx + splits["val"]))
    frac = float(params.get("frac", config.DEFAULT_FRAC))
    epochs = int(params.get("epochs", 60))
    lr = float(params.get("lr", 3e-3))
    seed = int(meta["params"].get("seed", 1234)) or 1234
    want = [w for w in (params.get("models") or LADDER_NAMES)]
    invalid = [w for w in want if w not in LADDER_NAMES]
    if invalid:
        raise ValueError(f"unknown model names: {invalid}")

    t_stats = _target_transform(ys, fit_idx)
    f_stats = _fit_features(Xs, fit_idx)
    ts = [_apply_target(t_stats, y) for y in ys]
    Xstd = [_std_one(f_stats, X) for X in Xs]

    model_id = params.get("model_id") or uuid.uuid4().hex[:10]
    mdir = MODELS_DIR / model_id
    mdir.mkdir(parents=True, exist_ok=True)

    fits: Dict[str, object] = {}
    torch_models: Dict[str, dict] = {}
    infos: Dict[str, dict] = {}
    preds_by_model: Dict[str, List[np.ndarray]] = {}

    for spec in LADDER:
        name = spec["name"]
        if name not in want:
            continue
        try:
            if name == "attn":
                ci = LEAN_FEATURES.index("attn/h2o")
                preds_by_model[name] = [X[:, ci].astype(np.float64) for X in Xs]
            elif name == "position":
                ci = LEAN_FEATURES.index("pos/rel")
                # [v2 fix] was -X[:, ci] (that ranks EARLY tokens first = anti-recency, so the card showed rho=-0.947).
                # Recency means: the later the token, the higher the score.
                preds_by_model[name] = [X[:, ci].astype(np.float64) for X in Xs]
            elif name == "linear":
                est = Ridge(alpha=1.0)
                Xtr = np.concatenate([Xstd[i] for i in fit_idx])
                ytr = np.concatenate([ts[i] for i in fit_idx])
                est.fit(Xtr, ytr)
                fits[name] = est
                preds_by_model[name] = [est.predict(X) for X in Xstd]
            elif name == "poly2":
                est = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge(alpha=10.0))
                Xtr = np.concatenate([Xstd[i] for i in fit_idx])
                ytr = np.concatenate([ts[i] for i in fit_idx])
                est.fit(Xtr, ytr)
                fits[name] = est
                preds_by_model[name] = [est.predict(X) for X in Xstd]
            elif name == "gbm":
                est = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08,
                                                    max_depth=4, random_state=seed)
                Xtr = np.concatenate([Xstd[i] for i in fit_idx])
                ytr = np.concatenate([ts[i] for i in fit_idx])
                est.fit(Xtr, ytr)
                fits[name] = est
                preds_by_model[name] = [est.predict(X) for X in Xstd]
                n_trees = getattr(est, "estimators_", None)
                infos[name] = {"n_trees": (int(n_trees.shape[0]) if n_trees is not None
                                           else len(getattr(est, "_predictors", [])))}
            elif name in ("mlp", "gru", "transformer"):
                net, state, info, preds = _train_torch(name, name, Xs, ts, f_stats,
                                                       {"train": fit_idx,
                                                        "val": splits["val"],
                                                        "holdout": splits["holdout"]},
                                                       epochs, lr, seed)
                torch_models[name] = {"class": name, "state": state}
                torch.save(state, mdir / f"{name}.pt")
                preds_by_model[name] = preds
                infos[name] = info
        except Exception as e:
            infos[name] = {"error": f"{type(e).__name__}: {e}"}

    if not preds_by_model:
        raise ValueError("no model could be trained")

    # evaluate every ladder entry (incl. the 2 built-in baselines) on val + holdout
    eval_splits = {sp: idx for sp, idx in splits.items() if idx}
    if set(fit_idx) != set(train_idx):     # tiny dataset: mark train+val as fit
        eval_splits.pop("train", None)
    cards: Dict[str, dict] = {}
    for name, preds in preds_by_model.items():
        entry = {"metrics": {}}
        for sp, idx in eval_splits.items():
            per = [_rank_metrics(ys[i], preds[i], frac) for i in idx]
            entry["metrics"][sp] = _agg(per)
        entry["info"] = infos.get(name, {})
        cards[name] = entry

    # feature importances for the linear model (standardised |coef|)
    if "linear" in fits:
        cards["linear"]["coef"] = {f: round(float(c), 4)
                                   for f, c in zip(LEAN_FEATURES, fits["linear"].coef_)}
    if "gbm" in fits:
        try:
            from sklearn.inspection import permutation_importance
            Xho = np.concatenate([Xstd[i] for i in (splits["holdout"] or splits["val"])])
            yho = np.concatenate([ts[i] for i in (splits["holdout"] or splits["val"])])
            pi = permutation_importance(fits["gbm"], Xho, yho, n_repeats=4, random_state=seed)
            cards["gbm"]["importance"] = {f: round(float(v), 4)
                                          for f, v in zip(LEAN_FEATURES, pi.importances_mean)}
        except Exception:
            pass

    # persist sklearn models
    if fits:
        joblib.dump(fits, mdir / "sklearn.joblib")
    # preview: first holdout (or val) sample, token-level oracle vs every model
    pv_idx = (splits["holdout"] or splits["val"] or splits["train"])[0]
    _toks_p = load_dataset_arrays(ds_id)[2]
    preview = {"item": pv_idx, "N": int(len(_toks_p[pv_idx])),
               "oracle": [round(float(v), 5) for v in ys[pv_idx]],
               "preds": {n: [round(float(v), 5) for v in
                             (preds[pv_idx] - np.min(preds[pv_idx])) /
                             (np.ptp(preds[pv_idx]) + 1e-12)]
                         for n, preds in preds_by_model.items()}}
    card = {"id": model_id, "dataset_id": ds_id, "created": time.time(),
            "params": {"models": want, "epochs": epochs, "lr": lr, "frac": frac,
                       "fit_items": fit_idx},
            "ladder": LADDER, "target": t_stats, "features": f_stats,
            "models": cards, "preview": preview}
    (mdir / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1,
                                               default=str), encoding="utf-8")
    return {"model_id": model_id, "dataset_id": ds_id,
            "trained": sorted(preds_by_model),
            "summary": {n: cards[n]["metrics"].get("holdout") or
                        cards[n]["metrics"].get("val") for n in cards}}

# --------------------------------------------------------------------------- catalogues
def list_datasets() -> List[dict]:
    out = []
    for p in sorted(DATASETS_DIR.glob("*/dataset.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": m["id"], "created": m["created"], "model_id": m["model_id"],
                        "source": m["source"], "n_items": len(m["split"]["train"]) +
                        len(m["split"]["val"]) + len(m["split"]["holdout"]),
                        "split": m["split"], "params": m["params"]})
        except Exception:
            continue
    return out

def list_models() -> List[dict]:
    out = []
    for p in sorted(MODELS_DIR.glob("*/card.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": c["id"], "dataset_id": c["dataset_id"], "created": c["created"],
                        "models": sorted(c["models"]),
                        "summary": {n: (cc["metrics"].get("holdout") or
                                        cc["metrics"].get("val") or {})
                                    for n, cc in c["models"].items()}})
        except Exception:
            continue
    return out

def get_model(model_id: str) -> dict:
    p = MODELS_DIR / model_id / "card.json"
    if not p.exists():
        raise ValueError(f"unknown model '{model_id}'")
    return json.loads(p.read_text(encoding="utf-8"))

def delete_model(model_id: str) -> dict:
    import shutil
    d = MODELS_DIR / model_id
    if not d.exists():
        raise ValueError(f"unknown model '{model_id}'")
    shutil.rmtree(d)
    return {"deleted": model_id}

def delete_dataset(ds_id: str) -> dict:
    import shutil
    d = DATASETS_DIR / ds_id
    if not d.exists():
        raise ValueError(f"unknown dataset '{ds_id}'")
    shutil.rmtree(d)
    return {"deleted": ds_id}
