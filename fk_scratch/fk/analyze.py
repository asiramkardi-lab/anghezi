"""Aggregate per-item JSON results produced by fk.experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

SINK = 4


def _wil(x, y):
    if len(x) < 2:
        return None
    try:
        st, p = wilcoxon(x, y, alternative="greater")
        return float(p)
    except Exception:
        return None


def _mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.mean(vals)), 4) if vals else None


def _median(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return round(float(np.median(vals)), 4) if vals else None


def f3_stats(items):
    rows = [it["f3"] for it in items if "f3" in it]
    if not rows:
        return {}
    out = {"n": len(rows)}
    for key in ("top", "random", "bottom"):
        dn = np.array([r[key]["delta_nll_remove"] for r in rows], dtype=float)
        kl = np.array([r[key]["kl_remove_mean"] for r in rows], dtype=float)
        out[key] = {"mean_delta_nll": round(float(dn.mean()), 5),
                    "median_delta_nll": round(float(np.median(dn)), 5),
                    "mean_kl": round(float(kl.mean()), 5),
                    "n_worse": int((dn > 0).sum())}
    t = np.array([r["top"]["delta_nll_remove"] for r in rows])
    r = np.array([r["random"]["delta_nll_remove"] for r in rows])
    b = np.array([r["bottom"]["delta_nll_remove"] for r in rows])
    p_tr = _wil(t, r)
    p_rb = _wil(r, b)
    order_ok = bool(t.mean() > r.mean() > b.mean())
    ps = sorted([p for p in (p_tr, p_rb) if p is not None])
    holm_ok = bool(len(ps) == 2 and min(1.0, 2 * ps[0]) < 0.05 and max(min(1.0, 2 * ps[0]), ps[1]) < 0.05)
    out["pairs"] = {"top_vs_random_wilcoxon_p": p_tr, "random_vs_bottom_wilcoxon_p": p_rb,
                    "mean_top_minus_random": round(float((t - r).mean()), 5),
                    "mean_random_minus_bottom": round(float((r - b).mean()), 5),
                    "wins_top_gt_random": int((t > r).sum()),
                    "wins_random_gt_bottom": int((r > b).sum())}
    out["verdict_v2"] = "strong" if (order_ok and holm_ok) else ("weak" if order_ok else "none")
    return out


def matrix_stats(items):
    per_method = {}
    for it in items:
        for nm, row in (it.get("methods") or {}).items():
            per_method.setdefault(nm, []).append(row)
    rows = []
    for nm, rows_m in per_method.items():
        s = [r["spearman"] for r in rows_m if r.get("spearman") is not None]
        k = [r["kendall"] for r in rows_m if r.get("kendall") is not None]
        rc = [r["recall_at_k"] for r in rows_m if r.get("recall_at_k") is not None]
        j = [r["jaccard"] for r in rows_m if r.get("jaccard") is not None]
        dn = [r["delta_nll_remove"] for r in rows_m if r.get("delta_nll_remove") is not None]
        kl = [r["kl_remove_mean"] for r in rows_m if r.get("kl_remove_mean") is not None]
        has = [r["has_scores"] for r in rows_m]
        rows.append({
            "method": nm,
            "spearman": round(float(np.mean(s)), 4) if s else None,
            "kendall": round(float(np.mean(k)), 4) if k else None,
            "recall_at_k": round(float(np.mean(rc)), 4) if rc else None,
            "jaccard": round(float(np.mean(j)), 4) if j else None,
            "delta_nll_remove": round(float(np.mean(dn)), 5) if dn else None,
            "kl_remove_mean": round(float(np.mean(kl)), 5) if kl else None,
            "has_scores": bool(np.mean(has) > 0.5),
            "n": len(rows_m),
        })
    rows.sort(key=lambda r: (r["spearman"] is None, -(r["spearman"] or -9)))
    return rows


def x5_stats(items):
    frac_items = [it for it in items if "x5_alt" in it]
    if not frac_items:
        return {}
    base_methods = {}
    for it in frac_items:
        for nm, row in (it.get("methods") or {}).items():
            if row.get("spearman") is not None:
                base_methods.setdefault(nm, []).append(row["spearman"])
    base = {nm: float(np.mean(v)) for nm, v in base_methods.items()}
    alt_items = [it["x5_alt"] for it in frac_items]
    out = {"n_items": len(alt_items), "base_mean_spearman": {k: round(v, 4) for k, v in base.items()}}
    for frac in alt_items[0].keys():
        alt_m = {}
        for block in alt_items:
            for nm, row in block[frac].items():
                if row.get("spearman") is not None:
                    alt_m.setdefault(nm, []).append(row["spearman"])
        means = {nm: float(np.mean(v)) for nm, v in alt_m.items()}
        common = sorted(set(base) & set(means))
        rho = spearmanr([base[n] for n in common], [means[n] for n in common]).statistic if len(common) >= 3 else None
        order_base = sorted(common, key=lambda n: -base[n])
        order_alt = sorted(common, key=lambda n: -means[n])
        top5 = [(nm, round(means[nm], 4)) for nm in order_alt[:5]]
        out[frac] = {"n_methods": len(common),
                     "spearman_method_order_vs_base": round(float(rho), 4) if rho is not None and np.isfinite(rho) else None,
                     "top5": top5,
                     "method_mean_spearman": {k: round(v, 4) for k, v in means.items()},
                     "order_base": order_base[:8], "order_alt": order_alt[:8]}
    return out


def analyze(out_dir: Path):
    items = []
    for p in sorted((out_dir / "items").glob("item_*.json")):
        rec = json.loads(p.read_text())
        if "error" in rec:
            print(f"  skip error item {rec.get('idx')}: {rec['error']}")
            continue
        items.append(rec)
    out = {"n_items": len(items), "out_dir": str(out_dir)}
    out["N_mean"] = round(float(np.mean([it["N"] for it in items])), 1) if items else None
    out["N_min"] = int(min(it["N"] for it in items)) if items else None
    out["N_max"] = int(max(it["N"] for it in items)) if items else None
    out["m_eff_mean"] = round(float(np.mean([it["m_eff"] for it in items])), 2) if items else None
    out["f3"] = f3_stats(items)
    x1 = [it["x1"] for it in items if "x1" in it]
    if x1:
        out["x1"] = {"n": len(x1),
                     "mean_spearman_batch_alt": _mean([x["rho_batch_alt"] for x in x1]),
                     "mean_jaccard_top20": _mean([x["jaccard_top20"] for x in x1]),
                     "mean_sum_ratio": _mean([x["sum_ratio"] for x in x1])}
    x2 = [it["x2"] for it in items if "x2" in it]
    if x2:
        out["x2"] = {"n": len(x2),
                     "mean_spearman_gap_compact": _mean([x["spearman_gap_compact"] for x in x2]),
                     "mean_kendall_gap_compact": _mean([x["kendall_gap_compact"] for x in x2]),
                     "mean_jaccard_top20": _mean([x["jaccard_top20"] for x in x2]),
                     "mean_sum_ratio_compact_gap": _mean([x["sum_ratio_compact_gap"] for x in x2]),
                     "mean_diff": _mean([x["mean_diff"] for x in x2])}
    x9 = [it["x9"] for it in items if "x9" in it]
    if x9:
        keys = sorted({k for x in x9 for k in x})
        out["x9"] = {"n": len(x9)}
        for key in keys:
            vals = [x.get(key) for x in x9 if x.get(key) is not None]
            out["x9"][key] = _mean(vals)
            out["x9"][key + "_n"] = len(vals)
    x8 = [it["x8"] for it in items if "x8" in it]
    if x8:
        out["x8"] = {"n": len(x8),
                     "mean_item_spearman_rho_vs_damage": _mean([x["spearman_rho_vs_damage"] for x in x8]),
                     "frac_negative": round(float(np.mean([x["spearman_rho_vs_damage"] < 0
                                                           for x in x8 if x["spearman_rho_vs_damage"] is not None])), 3)
                     if any(x["spearman_rho_vs_damage"] is not None for x in x8) else None}
    out["matrix"] = matrix_stats(items)
    okd = [it["oracle_keep_damage"] for it in items if "oracle_keep_damage" in it]
    if okd:
        out["oracle_keep_damage"] = {
            "n": len(okd),
            "mean_delta_nll_remove": _mean([x["delta_nll_remove"] for x in okd]),
            "mean_kl_remove_mean": _mean([x["kl_remove_mean"] for x in okd]),
        }
    out["x5"] = x5_stats(items)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    res = analyze(Path(args.out_dir))
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    print(txt)
    if args.write:
        Path(args.out_dir, "summary.json").write_text(txt)
    print("\n--- matrix (sorted by spearman) ---")
    print(f"{'method':18s} {'rho':>7s} {'tau':>7s} {'rec@K':>7s} {'jacc':>7s} {'dNLL':>8s} {'KL':>8s} {'scores':>6s}")
    for r in res["matrix"]:
        print(f"{r['method']:18s} {str(r['spearman']):>7s} {str(r['kendall']):>7s} "
              f"{str(r['recall_at_k']):>7s} {str(r['jaccard']):>7s} "
              f"{str(r['delta_nll_remove']):>8s} {str(r['kl_remove_mean']):>8s} {str(r['has_scores']):>6s}")


if __name__ == "__main__":
    main()
