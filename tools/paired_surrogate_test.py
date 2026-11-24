"""Paired comparison of learned surrogates against the recency rule on the 56-prompt dataset.

Recomputes the exact leave-one-prompt-out pipeline of
experiments/surrogate_analysis.py (same target transform, same standardisation,
same seed), keeps the per-prompt Spearman values, and then tests the paired
per-prompt differences (recency minus model) with a bootstrap CI and a
Wilcoxon signed-rank test.

Usage:
    backend/.venv/bin/python tools/paired_surrogate_test.py [dataset_id]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.stats_core import SINK, bootstrap_ci, nanmean, paired_wilcoxon, spearman  # noqa: E402
from experiments.surrogate_analysis import load_dataset  # noqa: E402

FRAC = 0.2
B = 5000
SEED = 0


def per_prompt_spearman(preds, Y):
    return [spearman(preds[i][SINK:], Y[i][SINK:]) for i in range(len(Y))]


def main() -> None:
    ds_id = sys.argv[1] if len(sys.argv) > 1 else "03bec3175f"
    ds_dir = ROOT / "backend" / "artifacts" / "learned" / "datasets" / ds_id
    X, Y, cats, fn, _ = load_dataset(ds_dir)
    n = len(X)

    allc = list(range(len(fn)))
    nopos = [c for c in allc if fn[c] not in ("pos/rel", "pos/is_sink")]
    med = float(np.median(np.concatenate(Y)[np.concatenate(Y) > 0]))
    T = [np.log1p(np.clip(y, 0, None) / med) for y in Y]
    pos = [np.arange(len(y), dtype=float) for y in Y]

    def loo_predict(cols, kind):
        preds = []
        for k in range(n):
            tr = [i for i in range(n) if i != k]
            Xtr = np.concatenate([X[i][:, cols] for i in tr])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            ytr = np.concatenate([T[i] for i in tr])
            est = Ridge(alpha=1.0) if kind == "ridge" else HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.08, random_state=0)
            est.fit((Xtr - mu) / sd, ytr)
            preds.append(est.predict((X[k][:, cols] - mu) / sd))
        return preds

    rho_rec = per_prompt_spearman(pos, Y)
    models = {
        "linear: all features": loo_predict(allc, "ridge"),
        "gbm: all features": loo_predict(allc, "gbm"),
        "linear: no position features": loo_predict(nopos, "ridge"),
    }

    out = {"dataset_id": ds_id, "n_prompts": n, "B": B, "seed": SEED, "models": {}}
    print(f"dataset {ds_id}  n_prompts={n}")
    print(f"recency(+position): mean rho = {nanmean(rho_rec):.4f}")
    for name, preds in models.items():
        rho_m = per_prompt_spearman(preds, Y)
        d = np.asarray(rho_rec, float) - np.asarray(rho_m, float)
        ci = bootstrap_ci(d, B=B, seed=SEED)
        p = paired_wilcoxon(rho_rec, rho_m)
        out["models"][name] = {
            "model_mean_rho": nanmean(rho_m),
            "diff_recency_minus_model": ci,
            "median_diff": float(np.median(d)),
            "n_recency_better": int((d > 0).sum()),
            "n_model_better": int((d < 0).sum()),
            "n_tie": int((d == 0).sum()),
            "wilcoxon_p_two_sided": p,
        }
        ps = f"Wilcoxon p = {p:.4g}" if p is not None else "all differences zero"
        print(f"{name:32s} mean rho = {nanmean(rho_m):.4f} | "
              f"paired diff = {ci['mean']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}] | "
              f"recency better on {out['models'][name]['n_recency_better']}/{n}, "
              f"model better on {out['models'][name]['n_model_better']}/{n} | {ps}")

    out_path = ROOT / "results" / f"paired_surrogate_test_{ds_id}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
