#!/usr/bin/env python3
"""مقایسهٔ ماتریسِ تازه (کدِ رفع‌شده، pass10) با ماتریسِ مرجع 20261120 — بند 3.1، سطر ۳۹ ممیزی.

برای هر مدلی که خامِ تازه‌اش موجود باشد:
  - اشتراکِ آیتم‌هایِ سالمِ هر دو اجرای (بدونِ error در هر دو)
  - برای هر روش: میانگینِ اسپیرمن/ΔNLL/جاکارد رویِ اشتراک، پیش و پس از رفع
  - همبستگیِ آیتم‌به‌آیتمِ ΔNLL (پیش‌درپس) برای روش‌هایِ متأثر از رفع
  - توافقِ کلیِ رتبه‌ای: اسپیرمنِ میانِ ρِ̄ روش‌ها (پیش ↔ پس) در هر مدل
خروجی: results/matrix_refresh_compare.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
# منابع/مقصد با متغیرهایِ محیطی جای‌گزین‌پذیرند (پیش‌فرض = مسیرهایِ رسمیِ pass10؛ دورِ یازدهم
# برایِ تولیدِ نسخهٔ نگهبان‌دارِ این مقایسه بدونِ دست‌زدن به فایل‌هایِ پین‌شده).
OFFICIAL = Path(os.environ.get("FUTUREKL_CMP_A") or ROOT / "results" / "experiments_full_20261120" / "matrix" / "raw")
REFRESH = Path(os.environ.get("FUTUREKL_CMP_B") or ROOT / "results" / "experiments_matrixrefresh" / "matrix" / "raw")
OUT = Path(os.environ.get("FUTUREKL_CMP_OUT") or ROOT / "results" / "matrix_refresh_compare.json")

# روش‌هایی که کدشان در ۲۵ نوامبر رفع شد (سطر ۳۹ DOCS_AUDIT / بند 6.13)
AFFECTED = ["fastgen", "pyramidkv", "adakv", "rocketkv", "snapkv"]
NO_SCORE = {"full_kv", "first_k", "last_k"}


def ok_items(raw: dict) -> dict[int, dict]:
    out = {}
    for it in raw["items"]:
        if "error" in it:
            continue
        out[it["idx"]] = it
    return out


def per_method_means(items: dict[int, dict], idx_common: list[int]) -> dict[str, dict[str, float]]:
    all_methods = set()
    for it in items.values():
        all_methods.update(it["methods"].keys())
    res = {}
    for m in sorted(all_methods):
        rho, dn, jc = [], [], []
        for i in idx_common:
            e = items[i]["methods"].get(m)
            if not e or "error" in e:
                continue
            if e.get("spearman") is not None:
                rho.append(e["spearman"])
            if e.get("delta_nll") is not None:
                dn.append(e["delta_nll"])
            if e.get("jaccard") is not None:
                jc.append(e["jaccard"])
        res[m] = {
            "rho_bar": round(float(np.mean(rho)), 4) if rho else None,
            "delta_nll_mean": round(float(np.mean(dn)), 6) if dn else None,
            "jaccard_mean": round(float(np.mean(jc)), 4) if jc else None,
            "n": len(dn),
        }
    return res


def main() -> None:
    if not REFRESH.is_dir():
        raise SystemExit(f"no refresh dir yet: {REFRESH}")
    report: dict[str, dict] = {}
    for f_new in sorted(REFRESH.glob("matrix__*.json")):
        model = f_new.name[len("matrix__"):-len(".json")]
        f_old = OFFICIAL / f_new.name
        if not f_old.is_file():
            continue
        old_raw = json.loads(f_old.read_text(encoding="utf-8"))
        new_raw = json.loads(f_new.read_text(encoding="utf-8"))
        oi, ni = ok_items(old_raw), ok_items(new_raw)
        common = sorted(set(oi) & set(ni))
        if not common:
            continue
        om, nm = per_method_means({k: oi[k] for k in common}, common), per_method_means({k: ni[k] for k in common}, common)
        rows = {}
        for m in sorted(om):
            o, n = om[m], nm[m]
            row = {
                "rho_old": o["rho_bar"], "rho_new": n["rho_bar"],
                "rho_shift": (round(n["rho_bar"] - o["rho_bar"], 4)
                              if o["rho_bar"] is not None and n["rho_bar"] is not None else None),
                "dnll_old": o["delta_nll_mean"], "dnll_new": n["delta_nll_mean"],
                "jaccard_old": o["jaccard_mean"], "jaccard_new": n["jaccard_mean"],
                "n": n["n"],
            }
            if m in AFFECTED:
                a = np.array([oi[i]["methods"][m]["delta_nll"] for i in common
                              if oi[i]["methods"].get(m, {}).get("delta_nll") is not None])
                b = np.array([ni[i]["methods"][m]["delta_nll"] for i in common
                              if ni[i]["methods"].get(m, {}).get("delta_nll") is not None])
                k = min(len(a), len(b))
                row["dnll_itemwise_spearman_old_new"] = (
                    round(float(spearmanr(a[:k], b[:k]).statistic), 4) if k > 3 else None)
            rows[m] = row
        sc = [m for m in om if m not in NO_SCORE and om[m]["rho_bar"] is not None and nm[m]["rho_bar"] is not None]
        ro = [om[m]["rho_bar"] for m in sc]
        rn = [nm[m]["rho_bar"] for m in sc]
        sc_x = [m for m in sc if m != "fastgen"]
        shifts_x = [abs(nm[m]["rho_bar"] - om[m]["rho_bar"]) for m in sc_x]
        report[model] = {
            "n_common_items": len(common),
            "dropped_only_old": sorted(set(oi) - set(ni)),
            "dropped_only_new": sorted(set(ni) - set(oi)),
            "cross_method_spearman_old_new": round(float(spearmanr(ro, rn).statistic), 4) if len(sc) > 3 else None,
            "cross_method_spearman_old_new_ex_fastgen": (
                round(float(spearmanr([om[m]["rho_bar"] for m in sc_x],
                                      [nm[m]["rho_bar"] for m in sc_x]).statistic), 4) if len(sc_x) > 3 else None),
            "max_abs_rho_shift_ex_fastgen": round(float(max(shifts_x)), 4) if shifts_x else None,
            "n_methods_scored": len(sc),
            "per_method": rows,
        }
    n_models = len(report)
    # سربرگِ result.json گامِ تازه (آمارِ analyze_matrix با بازنمونه) برای پین‌پذیریِ آسان
    f_res = REFRESH.parent / "result.json"
    if f_res.is_file():
        res = json.loads(f_res.read_text(encoding="utf-8"))
        pm = (res.get("result") or {}).get("per_model", {})
        for model, r in report.items():
            for full_id, stats in pm.items():
                if full_id.endswith(model):
                    fg = stats["methods"]["fastgen"]
                    r["fastgen_headline"] = {
                        "rho_new": round(fg["spearman"]["mean"], 4),
                        "rho_new_lo": round(fg["spearman"]["lo"], 3),
                        "rho_new_hi": round(fg["spearman"]["hi"], 3),
                        "dnll_new": round(fg["delta_nll"]["mean"], 3),
                    }
    OUT.write_text(json.dumps({"official": str(OFFICIAL.relative_to(ROOT)),
                               "refresh": str(REFRESH.relative_to(ROOT)),
                               "affected_methods": AFFECTED,
                               "n_models_compared": n_models,
                               "models": report},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({n_models} models)")
    for model, r in report.items():
        print(f"{model}: items={r['n_common_items']} cross-rho={r['cross_method_spearman_old_new']}")
        for m in AFFECTED:
            row = r["per_method"].get(m)
            if row:
                print(f"  {m}: rho {row['rho_old']} -> {row['rho_new']} (shift {row['rho_shift']})")


if __name__ == "__main__":
    main()
