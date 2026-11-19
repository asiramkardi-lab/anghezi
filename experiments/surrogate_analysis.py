"""CPU-only analysis of a learned-surrogate dataset (backend/artifacts/learned/datasets/<id>).
Answers: does any cheap model beat plain recency, and does anything remain once position is removed?
Works for schema 1 (items interleaved with errors) and schema 2 (aligned items)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .stats_core import (SINK, bootstrap_ci, budget_k, jaccard, nanmean, partial_spearman, spearman, top_set)


def load_dataset(ds_dir: Path):
    z = np.load(Path(ds_dir) / "data.npz", allow_pickle=True)
    meta = json.loads((Path(ds_dir) / "dataset.json").read_text(encoding="utf-8"))
    n = int(z["n_items"])
    X = [z[f"x{i}"].astype(float) for i in range(n)]
    Y = [z[f"y{i}"].astype(float) for i in range(n)]
    ok = [it for it in meta["items"] if "N" in it]          # schema-1 safe: drop error rows
    cats = [ok[i].get("category", "") for i in range(n)]
    return X, Y, cats, meta["feature_names"], meta.get("split")


def _fit_predict(Xtr, ytr, Xte, kind):
    est = Ridge(alpha=1.0) if kind == "ridge" else HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.08, random_state=0)
    est.fit(Xtr, ytr)
    return est.predict(Xte)


def analyze_dataset(ds_dir: Path, frac: float = 0.2) -> dict:
    X, Y, cats, fn, _ = load_dataset(ds_dir)
    n = len(X)
    if n < 6:
        return {"error": f"only {n} prompts", "n_prompts": n}
    ipos, isink = fn.index("pos/rel"), fn.index("pos/is_sink")
    allc = list(range(len(fn)))
    nopos = [c for c in allc if fn[c] not in ("pos/rel", "pos/is_sink")]
    noposattn = [c for c in nopos if not fn[c].startswith("attn/")]
    # target: log1p(y/median>0), standardised on all prompts but each fold standardises features on its train part
    med = float(np.median(np.concatenate(Y)[np.concatenate(Y) > 0]))
    T = [np.log1p(np.clip(y, 0, None) / med) for y in Y]
    pos = [np.arange(len(y), dtype=float) for y in Y]

    def metrics(pred, y):
        K = budget_k(len(y), frac)
        return (spearman(pred[SINK:], y[SINK:]),
                len(top_set(pred, K) & top_set(y, K)) / K,
                jaccard(top_set(pred, K), top_set(y, K)))

    res: Dict[str, dict] = {}

    def add(name, preds):
        r = [metrics(preds[i], Y[i]) for i in range(n)]
        pa = [partial_spearman(preds[i][SINK:], Y[i][SINK:], [pos[i][SINK:]]) for i in range(n)]
        res[name] = {"spearman": bootstrap_ci([a for a, _, _ in r]), "recall_at_k": nanmean([b for _, b, _ in r]),
                     "jaccard": nanmean([c for _, _, c in r]),
                     "partial_spearman_given_position": bootstrap_ci(pa)}

    add("recency(+position)", pos)
    add("attn/h2o (raw)", [x[:, fn.index("attn/h2o")] for x in X])
    for name, cols, kind in (("linear: all features", allc, "ridge"),
                             ("linear: no position features", nopos, "ridge"),
                             ("linear: no position, no attention", noposattn, "ridge"),
                             ("gbm: all features", allc, "gbm"),
                             ("gbm: no position features", nopos, "gbm")):
        preds = []
        for k in range(n):                                       # leave-one-prompt-out
            tr = [i for i in range(n) if i != k]
            Xtr = np.concatenate([X[i][:, cols] for i in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            ytr = np.concatenate([T[i] for i in tr])
            preds.append(_fit_predict((Xtr - mu) / sd, ytr, (X[k][:, cols] - mu) / sd, kind))
        add(name, preds)
    rp = [spearman(pos[i][SINK:], Y[i][SINK:]) for i in range(n)]
    feat_pos = {f: nanmean([spearman(x[SINK:, j], pos[i][SINK:]) for i, x in enumerate(X) if x[SINK:, j].std() > 0])
                for j, f in enumerate(fn)}
    by_cat = {c: nanmean([rp[i] for i in range(n) if cats[i] == c]) for c in sorted(set(cats))}
    best_model = max((k for k in res if k.startswith(("linear", "gbm"))),
                     key=lambda k: res[k]["spearman"]["mean"])
    rec = res["recency(+position)"]["spearman"]["mean"]
    out = {"n_prompts": n, "oracle_vs_position": bootstrap_ci(rp), "oracle_vs_position_by_category": by_cat,
           "models": res, "feature_vs_position_rho": feat_pos, "best_learned": best_model,
           "learned_beats_recency": bool(res[best_model]["spearman"]["mean"] > rec),
           "verdict": ("learned_surrogate_not_better_than_recency" if res[best_model]["spearman"]["mean"] <= rec
                       else "learned_surrogate_beats_recency")}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = analyze_dataset(Path(a.dataset_dir))
    txt = json.dumps(r, ensure_ascii=False, indent=1, default=float)
    print(txt if not a.out else f"wrote {a.out}")
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
