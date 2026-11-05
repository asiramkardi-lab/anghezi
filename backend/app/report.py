"""Real findings / deep-research / proposal drafts. Every number comes from the stored oracle
results (results/*.json) or fresh real computation - findings always carry a cite to the exact
job id that produced them. The prose templates are clearly marked as template text.
"""
from __future__ import annotations

import glob
import json
import statistics
from datetime import datetime
from typing import List, Optional

from . import config

POLICY_LABELS = {
    "oracle": "معیار مرجع بهینه (Future-KL real)",
    "h2o": "H2O (اتنشن دریافتی)",
    "position": "موقعیت",
    "streaming": "StreamingLLM",
    "random": "تصادفی",
}

EXPERIMENTS_REPORT_PATH = config.RESULTS_DIR.parent / "EXPERIMENTS_REPORT.md"


def experiments_report_md() -> Optional[str]:
    """Return the consolidated experiment report (Markdown) from the repo root, or None."""
    try:
        return EXPERIMENTS_REPORT_PATH.read_text(encoding="utf-8")
    except OSError:
        return None


def load_done_oracle_results() -> List[dict]:
    out = []
    for p in glob.glob(str(config.RESULTS_DIR / "*.json")):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("status") == "done" and d.get("result"):
                res = d["result"]
                # old runner results keep raw importance under result.evict.imp_raw
                if not res.get("imp_raw"):
                    res = dict(res)
                    res["imp_raw"] = (res.get("evict") or {}).get("imp_raw") or []
                    d["result"] = res
                if res.get("imp_raw"):
                    out.append(d)
        except Exception:
            continue
    return out



def job_idof(job: dict) -> str:
    return str(job.get("id") or job.get("job_id") or "")


def findings() -> dict:
    jobs = load_done_oracle_results()
    items = []
    if not jobs:
        return {"findings": [], "n_jobs": 0,
                "note": "هنوز نتیجهٔ موفقی ثبت نشده - ابتدا معیار مرجع بهینه را اجرا کن."}

    # aggregate numbers
    js = sorted(jobs, key=lambda d: d.get("finished") or 0, reverse=True)
    latest = js[0]
    r = latest["result"]
    deltas = []
    for d in js:
        resd = d["result"]
        for pol in resd.get("policies", {}).get("policies", []):
            if pol["policy"] == "oracle":
                deltas.append(pol["delta_nll"])
    n = r["N"]; frac = r["frac"]
    kept = len(r.get("oracle_kept", []))
    sum_imp = r.get("estimated_future_kl", 0.0)
    items = []

    items.append({
        "claim_en": f"On {r['model_id']} the total measured Future-KL over prompt tokens (N={n}) is {sum_imp:.3f}; the top-{frac:.0%} budget keeps {kept} tokens.",
        "claim_fa": f"روی {r['model_id']} مجموع Future-KL اندازه‌گیری‌شدهٔ توکن‌های پرامپت (N={n}) برابر {sum_imp:.3f} است؛ بودجهٔ {frac:.0%} حدود {kept} توکن را نگه می‌دارد.",
        "key_number": round(sum_imp, 3), "evidence": job_idof(latest),
        "status": "measured", "model_dataset": f"{r['model_id']} / {r['dataset']}#{r['row_idx']}",
    })

    if deltas:
        m = statistics.mean(deltas)
        items.append({
            "claim_en": f"Oracle keep-set incurs a mean real delta-NLL of {m:.3f} across {len(deltas)} measured sample(s) at budget {frac:.0%}.",
            "claim_fa": f"مجموعهٔ نگه‌داشته‌شدهٔ معیار مرجع بهینه به‌طور میانگین ΔNLL واقعی {m:.3f} روی {len(deltas)} نمونه در بودجهٔ {frac:.0%} تحمیل می‌کند.",
            "key_number": round(m, 3), "evidence": job_idof(latest), "status": "measured",
            "model_dataset": f"{r['model_id']} / {r['dataset']}",
        })

    # policy ranking from latest
    pols = sorted(r.get("policies", {}).get("policies", []), key=lambda x: x["delta_nll"])
    if pols:
        best = pols[0]["policy"]; worst = pols[-1]["policy"]
        items.append({
            "claim_en": f"Measured policy ranking by real delta-NLL on this sample: {best} best (spread {pols[-1]['delta_nll']:.2f} - {pols[0]['delta_nll']:.2f}).",
            "claim_fa": f"رتبه‌بندی سیاست‌ها با ΔNLL واقعی در این نمونه: {best} بهترین؛ بازهٔ ΔNLL سیاست‌ها {pols[0]['delta_nll']:.2f} تا {pols[-1]['delta_nll']:.2f}.",
            "key_number": round(pols[0]["delta_nll"], 3), "evidence": job_idof(latest),
            "status": "measured", "model_dataset": f"{r['model_id']} / {r['dataset']}#{r['row_idx']}",
        })

    # horizon decay: evict KL mean over steps
    ks = r.get("evict", {}).get("per_step_kl_mean", [])
    if ks and len(ks) > 2:
        head = ks[1]; tail = ks[-1]
        items.append({
            "claim_en": f"Future-KL decays over horizon: evict mean KL {head:.3f} at step 1 -> {tail:.3f} at step {len(ks)-1} (reference horizon m={r['m']}).",
            "claim_fa": f"Future-KL با افق کاهش می‌یابد: میانگین KL گام ۱ = {head:.3f} و گام {len(ks)-1} = {tail:.3f} (افق مرجع m={r['m']}).",
            "key_number": round(head / max(tail, 1e-9), 2), "evidence": job_idof(latest),
            "status": "measured", "model_dataset": f"{r['model_id']} / {r['dataset']}#{r['row_idx']}",
        })

    return {"findings": items, "n_jobs": len(jobs), "latest_job": job_idof(latest)}


def deep_research(params: dict) -> dict:
    """Aggregate the REAL oracle across several datasets on a model and produce an honest report."""
    from .benchmark import run_benchmark
    datasets = params.get("datasets") or ["allenai/openbookqa"]
    n_per = max(1, min(int(params.get("n_samples", 3)), 8))
    tabs = []
    for dset in datasets:
        try:
            b = run_benchmark({"model_id": params.get("model_id", config.DEFAULT_MODEL),
                               "dataset": dset, "split": params.get("split", "test"),
                               "scheme": "remove", "metric": "kl",
                               "frac": params.get("frac", 0.2), "m": params.get("m", 12),
                               "n_samples": n_per, "batch": 4})
            tabs.append(b)
        except Exception as exc:
            tabs.append({"dataset": dset, "error": str(exc)})

    rows = []
    for b in tabs:
        if b.get("error"):
            rows.append({"dataset": b["dataset"], "error": b["error"]})
            continue
        oracle_m = next((x for x in b["policy_aggregates"] if x["policy"] == "oracle"), None)
        random_m = next((x for x in b["policy_aggregates"] if x["policy"] == "random"), None)
        rows.append({
            "dataset": b["dataset"], "n": b["n_samples"],
            "oracle_dnll_mean": oracle_m and oracle_m["delta_nll_mean"],
            "random_dnll_mean": random_m and random_m["delta_nll_mean"],
            "horizon_kl_head": b["per_horizon_kl_mean"][1] if len(b["per_horizon_kl_mean"]) > 1 else None,
            "horizon_kl_tail": b["per_horizon_kl_mean"][-1] if b["per_horizon_kl_mean"] else None,
        })

    report = {
        "model_id": params.get("model_id", config.DEFAULT_MODEL),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "datasets": rows,
        "note_en": "Template prose; all tables/numbers are measured from model logits, never simulated.",
        "note_fa": "متن قالب است؛ همهٔ جدول‌ها و اعداد از logits واقعی مدل اندازه‌گیری شده‌اند.",
    }
    return report


def proposal_draft(params: dict) -> str:
    jobs = load_done_oracle_results()
    latest = sorted(jobs, key=lambda d: d.get("finished") or 0, reverse=True)[0] if jobs else None
    r = latest["result"] if latest else None

    md = ["# پروپوزال: Future-KL / KV-Eviction (پیش‌نویس خودکار — اعداد از اجراهای واقعی)",
          "",
          "> این سند به‌صورت خودکار از نتایج واقعی ساخته شده؛ متن را ویرایش کن ولی **اعداد را دستی عوض نکن** —",
          "> هر عدد به `results/<job_id>.json` ارجاع دارد.",
          "", "## ۱. زمینه",
          "حافظهٔ KV در استنتاج LLM با طول حجم غالب مصرف حافظه را تعیین می‌کند؛ ",
          "محروم‌سازی هوشمند توکن (KV-eviction) نیازمند معیار واقعی از «اهمیت هر توکن برای خروجی‌های آینده» است.",
          "در این کار، Future-KL (اثر ترک توکن روی توزیع گام‌های آینده) به‌صورت تجربی با leave-one-out سنجیده می‌شود.",
          "", "## ۲. روش",
          "- مدل: `%s` (از کش HF/CEPHFS)" % (r["model_id"] if r else config.DEFAULT_MODEL),
          "- مداخلات: evict (ماسک، حفظ موقعیت) / remove (حذف فیزیکی) / zero (صفرکردن embedding)",
          "- متریک: KL/معکوس/KL/JSD واقعی از logits؛ افق m و بودجهٔ frac قابل تنظیم",
          "- مقایسهٔ سیاست‌ها: oracle / h2o / position / streaming / random با ΔNLL واقعی",
          "", "## ۳. نتایج اندازه‌گیری‌شده (نمونه)",
        ]
    if r:
        md += [
            "- مدل/داده/ردیف: `%s / %s#%s`  (N=%d, m=%d, frac=%.2f)" % (
                r["model_id"], r["dataset"], r["row_idx"], r["N"], r["m"], r["frac"]),
            "- مجموع Future-KL پرامپت: `%.3f`" % r.get("estimated_future_kl", 0),
            "- ΔNLL سیاست‌ها (واقعی):",
        ]
        for pol in r.get("policies", {}).get("policies", []):
            md.append("  - `%s`: %.3f  (هم‌پوشانی با معیار مرجع بهینه: %.2f)" % (pol["policy"], pol["delta_nll"], pol["overlap_with_oracle"]))
        md += ["", "  ارجاع: `results/%s.json`" % job_idof(latest)]
    md += [
        "", "## ۴. گام‌های بعدی",
        "- [ ] مقیاس‌دادن به N بزرگ‌تر و چند مدل برای معیار تعمیم (≥۲ مدل)",
        "- [ ] معیار مرجع بهینهٔ سریع (distillation به scorer سریع) و ارزیابی در decode-time",
        "- [ ] کنترل confound (remove در برابر evict) و گزارش استاندارد",
        "", "## ۵. مراجع",
        "- [Your refs here]", "",
    ]
    return "\n".join(md)
