"""Position-residualized Future-KL (reviewer item: is the judge just recency?).

Two stored-data analyses on CPU, no GPU:

A. X2 official raw arrays (27 prompts, gemma-3-4b-pt, cap 512, m 32):
   residualize rank(importance) on rank(position), then score `h2o` against the
   residual (this is the Chapter-6 companion metric the reviewer asked for,
   evaluated on the only method whose token scores are stored per prompt).

B. Surrogate dataset 03bec3175f (56 prompts, 16 features):
   for every non-position feature, the Spearman of the feature with importance
   controlling for position (partial) -- i.e. the CONTENT signal left after the
   position channel is removed; plus a leave-one-prompt-out linear model on the
   non-position features evaluated against the residualized importance; plus a
   random baseline with the same treatment.

Run:  backend/.venv/bin/python tools/residualized_importance.py
Out:  results/residualized_importance.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.stats_core import SINK, bootstrap_ci, paired_wilcoxon, partial_spearman, spearman  # noqa: E402
from experiments.surrogate_analysis import _fit_predict, load_dataset  # noqa: E402

X2_RAW = ROOT / "results" / "experiments_full_20261120" / "x2" / "raw"
DS = ROOT / "backend" / "artifacts" / "learned" / "datasets" / "03bec3175f"
OUT = ROOT / "results" / "residualized_importance.json"


def resid_on(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rank-based residual of y given x (same convention as stats_core.r2_rank)."""
    ry, rx = rankdata(y), rankdata(x)
    if np.allclose(rx.std(), 0):
        return ry - ry.mean()
    b = np.polyfit(rx, ry, 1)
    return ry - np.polyval(b, rx)


def part_a() -> dict:
    rows = []
    for f in sorted(X2_RAW.glob("*.npz")):
        z = np.load(f)
        N = int(json.loads(str(z["__meta__"]))["N"])
        imp = np.nanmean(z["remove_D"].astype(float), axis=1)[:N][SINK:]
        if len(imp) < 8:
            continue
        pos = np.arange(SINK, N, dtype=float)
        h = z["h2o"].astype(float)[SINK:N] if "h2o" in z else None
        row = {"id": f.stem, "N": N,
               "rho_imp_pos": spearman(imp, pos),
               "resid_share": float(np.var(resid_on(imp, pos)) / np.var(rankdata(imp)))}
        if h is not None:
            row["partial_h2o_given_pos"] = partial_spearman(h, imp, [pos])
            row["rho_h2o_raw"] = spearman(h, imp)
        rows.append(row)
    out = {"n": len(rows), "rows": rows}
    for k in ("rho_imp_pos", "rho_h2o_raw", "partial_h2o_given_pos", "resid_share"):
        vals = [r[k] for r in rows if k in r]
        out[k] = bootstrap_ci(vals, B=5000, seed=0)
    return out


def part_b() -> dict:
    X, Y, cats, names, _ = load_dataset(DS)
    pos_col = names.index("pos/rel")
    drop = {pos_col, names.index("pos/is_sink")}
    feat_cols = [i for i in range(len(names)) if i not in drop]
    rng = np.random.default_rng(0)

    per: dict[str, list] = {n: [] for n in names if n not in ("pos/rel", "pos/is_sink")}
    per["random"] = []
    linear_resid, linear_raw = [], []

    for i in range(len(Y)):
        x, y = X[i][SINK:], Y[i][SINK:]
        keep = np.isfinite(y)
        x, y = x[keep], y[keep]
        if len(y) < 16:
            continue
        pos = x[:, pos_col]
        for j, name in enumerate(names):
            if name in ("pos/rel", "pos/is_sink"):
                continue
            per[name].append(partial_spearman(x[:, j], y, [pos]))
        per["random"].append(partial_spearman(rng.random(len(y)), y, [pos]))
        # leave-one-prompt-out linear on non-position features
        tr = [k for k in range(len(Y)) if k != i]
        Xtr = np.concatenate([X[k][SINK:] for k in tr])[:, feat_cols]
        ytr = np.concatenate([Y[k][SINK:] for k in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        pred = _fit_predict((Xtr - mu) / sd, ytr, (x[:, feat_cols] - mu) / sd, "ridge")
        linear_raw.append(spearman(pred, y))
        linear_resid.append(partial_spearman(pred, y, [pos]))

    table = {}
    for name, vals in per.items():
        if not vals:
            continue
        table[name] = bootstrap_ci(vals, B=5000, seed=0)
    res = {
        "n_prompts": max(len(v) for v in per.values()),
        "partial_vs_importance_control_position": table,
        "linear_no_position_features": {
            "rho_vs_raw_imp": bootstrap_ci(linear_raw, B=5000, seed=0),
            "rho_vs_residualized_imp": bootstrap_ci(linear_resid, B=5000, seed=0),
        },
    }
    # paired tests: each feature vs the random baseline (same prompts)
    tests = {}
    for name, vals in per.items():
        if name == "random" or not vals:
            continue
        n = min(len(vals), len(per["random"]))
        p = paired_wilcoxon(np.array(vals[:n]), np.array(per["random"][:n]), alternative="greater")
        tests[name] = {"wilcoxon_p_greater_than_random": p,
                       "mean_minus_random": float(np.mean(np.array(vals[:n]) - np.array(per["random"][:n])))}
    res["paired_vs_random"] = tests
    return res


def main() -> int:
    out = {"a_x2_h2o_residualized": part_a(), "b_surrogate_content": part_b()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    a = out["a_x2_h2o_residualized"]
    print(f"A) X2 ({a['n']} prompts): rho(imp,pos)={a['rho_imp_pos']['mean']:.3f}  "
          f"h2o raw={a['rho_h2o_raw']['mean']:.3f}  h2o partial|pos={a['partial_h2o_given_pos']['mean']:.3f} "
          f"[{a['partial_h2o_given_pos']['lo']:.3f},{a['partial_h2o_given_pos']['hi']:.3f}]  "
          f"residual share of imp-rank variance={a['resid_share']['mean']:.3f}")
    print(f"B) surrogate content (n={out['b_surrogate_content']['n_prompts']}):")
    tbl = out["b_surrogate_content"]["partial_vs_importance_control_position"]
    for name, ci in sorted(tbl.items(), key=lambda kv: -kv[1]["mean"])[:20]:
        star = " *" if ci["lo"] > 0 else ("  (-)" if ci["hi"] < 0 else "")
        print(f"   partial rho {name:18s} = {ci['mean']:+.3f} [{ci['lo']:+.3f},{ci['hi']:+.3f}]{star}")
    lin = out["b_surrogate_content"]["linear_no_position_features"]
    print(f"   linear(no-pos) vs raw imp   = {lin['rho_vs_raw_imp']['mean']:.3f} "
          f"[{lin['rho_vs_raw_imp']['lo']:.3f},{lin['rho_vs_raw_imp']['hi']:.3f}]")
    print(f"   linear(no-pos) vs resid imp = {lin['rho_vs_residualized_imp']['mean']:.3f} "
          f"[{lin['rho_vs_residualized_imp']['lo']:.3f},{lin['rho_vs_residualized_imp']['hi']:.3f}]")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
