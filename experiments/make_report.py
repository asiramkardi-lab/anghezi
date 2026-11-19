"""Builds REPORT.md / REPORT.html (+ PDF if playwright is available) / summary.json from <out>/*/result.json.
Works with partial results: every step that did not run is listed as 'not run'."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import common
from .analysis import PREREG

ORDER = [("x1", "X1 — کفِ نویزِ عددی"), ("x2", "X2 — کنترلِ موقعیت (و X7: attention)"),
         ("x6", "X6 — remove در برابرِ evict و zero"), ("x9", "X9 — ممیزیِ پایداریِ ادامهٔ مرجع"),
         ("div", "حساسیت به نوعِ واگرایی"), ("x5", "X5 — حساسیت به بودجه"), ("x3", "X3 — ناسازگاریِ لایهٔ deep"),
         ("matrix", "X4 و X8 — آمار و اعتبارِ ملاکیِ ماتریسِ ۲۵ روش"), ("surrogate", "جانشینِ آموختنی")]
VERDICT_FA = {
    "noise_negligible": "نویز ناچیز است", "noise_material": "نویز قابلِ‌توجه است",
    "position_dominant": "جایگاه/حساسیتِ موضعی تقریباً همهٔ نمره را توضیح می‌دهد",
    "mixed": "نتیجهٔ ترکیبی: بخشی جایگاه، بخشی محتوا", "content_matters": "محتوا سهمِ قابل‌ملاحظه دارد",
    "sanity_holds_under_evict": "آزمونِ sanity زیرِ evict هم برقرار است", "sanity_weak_under_evict": "زیرِ evict ضعیف است", "sanity_fails_under_evict": "زیرِ evict برقرار نیست", "undetermined": "نامشخص",
    "stable": "پایدار", "moderate": "متوسط", "continuation_dependent": "وابسته به ادامهٔ مرجع",
    "vacuous_no_distinct_continuations": "آزمون تهی است (ادامه‌ها متفاوت نبودند)",
    "robust_to_divergence": "نتیجه به نوعِ واگرایی حساس نیست", "divergence_sensitive": "نتیجه به نوعِ واگرایی حساس است",
    "ranking_stable_across_budgets": "رتبهٔ روش‌ها با بودجه پایدار است", "budget_sensitive": "رتبه با بودجه عوض می‌شود",
    "criterion_supported": "اعتبارِ ملاکی تأیید شد", "criterion_not_established": "اعتبارِ ملاکی ثابت نشد",
    "inconsistency_explained_by_cap": "ناسازگاری با سقفِ طول توضیح داده می‌شود",
    "inconsistency_not_explained_by_cap": "ناسازگاری با سقفِ طول توضیح داده نمی‌شود",
    "learned_surrogate_not_better_than_recency": "جانشین از «آخرِ متن» بهتر نیست",
    "learned_surrogate_beats_recency": "جانشین از «آخرِ متن» بهتر است", "no_data": "داده‌ای نیست"}


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(c):
    return "—" if not c else f"{f(c.get('mean'))} [{f(c.get('lo'))}، {f(c.get('hi'))}]"


def _fig_x2(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font(plt)
    o = res["overall"]
    keys = [("r2_pos", "فقط جایگاه"), ("r2_swap", "فقط پروفایلِ swap"), ("r2_both", "هر دو")]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    vals = [o[k]["mean"] for k, _ in keys]
    ax.bar(range(3), vals, color=["#2563eb", "#7c3aed", "#dc2626"])
    ax.axhline(PREREG["x2_position_dominant_r2"], ls="--", c="gray")
    ax.axhline(PREREG["x2_content_matters_r2"], ls=":", c="gray")
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in keys]); ax.set_ylim(0, 1.05)
    ax.set_title("سهمِ واریانسِ رتبهٔ oracle که توضیح داده می‌شود (R²)")
    for i, v in enumerate(vals):
        ax.text(i, v + .02, f(v, 2), ha="center")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def _setup_font(plt):
    from matplotlib import font_manager as fm
    for p in [Path(__file__).resolve().parents[1] / "assets" / "Vazirmatn-Regular.ttf"]:
        if p.exists():
            fm.fontManager.addfont(str(p))
    plt.rcParams["font.family"] = ["Vazirmatn", "DejaVu Sans"]


def _fig_surr(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font(plt)
    m = res["models"]
    names = list(m)
    vals = [m[k]["spearman"]["mean"] for k in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(range(len(names)), vals, color=["#dc2626" if n.startswith("recency") else "#2563eb" for n in names])
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.axvline(0, c="k", lw=.8)
    ax.set_title("Spearman با oracle (leave-one-prompt-out)")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def section(name, title, r, outdir):
    L = [f"## {title}", ""]
    if r is None:
        return L + ["> **اجرا نشده.** نتیجه‌ای برای این گام وجود ندارد.", ""]
    st = r["status"]
    tag = {"ok": "✅ موفق", "partial": "⚠️ ناقص (بعضی promptها خطا دادند)", "failed": "❌ شکست"}.get(st, st)
    L.append(f"**وضعیت:** {tag}" + ("  ·  **داده‌ی مصنوعی (فقط تست خط لوله، بی‌اعتبار)**" if r.get("synthetic") else ""))
    if r.get("error"):
        L.append(f"\n**خطا:** `{r['error']}`")
    res = r.get("result") or {}
    v = res.get("verdict")
    if v:
        L.append(f"\n**حکم:** `{v}` — {VERDICT_FA.get(v, '')}")
    if res.get("n_errors"):
        L.append(f"\n**promptهای ناموفق:** {res['n_errors']} از {res.get('n_expected_prompts')} (جزئیات: `{name}/errors.jsonl`)")
    L.append("")
    if name == "x1" and res:
        L += ["| مقایسه | Spearman | Jaccard(top20) | کفِ نویز (میانگین) | سهمِ token های بالاتر از کف | بیت‌به‌بیت؟ |", "|---|---|---|---|---|---|"]
        for k, c in res["comparisons"].items():
            L.append(f"| {k} | {ci(c['spearman'])} | {ci(c['jaccard_top20'])} | {f(c['floor_mean'], 6)} | {ci(c['frac_above_floor'])} | {'بله' if c['bitwise_equal_all'] else 'خیر'} |")
        L += ["", "**یادداشت‌ها:** " + (" ".join(res["notes"]) or "مورد خاصی نیست."), "",
              f"قاعدهٔ پیش‌ثبت‌شده: اگر Spearman کمتر از {PREREG['x1_material_spearman']} باشد، تغییر «مادی» است."]
    if name == "x2" and res:
        o = res["overall"]
        L += [f"تعداد promptها: {res['n_prompts']}" + ("  ⚠️ کمتر از ۳۰ (برای ادعا کافی نیست)" if res.get("n_below_30_warning") else ""), "",
              "| سنجه | مقدار [بازهٔ ۹۵٪] |", "|---|---|"]
        for k in ("rho_imp_pos", "rho_imp_swap", "rho_swap_pos", "partial_imp_pos_given_swap", "partial_imp_swap_given_pos",
                  "r2_pos", "r2_swap", "r2_both", "content_share", "rho_h2o_imp", "partial_h2o_imp_given_pos"):
            if k in o:
                L.append(f"| {k} | {ci(o[k])} |")
        L += ["", f"**توصیهٔ Gate 2:** {res['gate2_recommendation']}", "",
              f"آستانه‌های پیش‌ثبت‌شده: جایگاه‌غالب اگر R² ≥ {PREREG['x2_position_dominant_r2']}، محتوا‌مهم اگر R² ≤ {PREREG['x2_content_matters_r2']}."]
        try:
            fp = outdir / "fig_x2.png"; _fig_x2(res, fp); L += ["", "![](fig_x2.png)"]
        except Exception as e:                                       # noqa: BLE001
            L.append(f"(شکل ساخته نشد: {e})")
    if name == "x6" and res:
        L += ["| oracle ساخته‌شده با | top | random | bottom | p(top>random) | حکم |", "|---|---|---|---|---|---|"]
        for k, s in res["sanity"].items():
            L.append(f"| {k} | {f(s['top'])} | {f(s['random'])} | {f(s['bottom'])} | {f(s['p_top_gt_random'], 4)} | {s['verdict']} |")
        o = res["overall"]
        L += ["", "| همبستگی نقشه‌ها | Spearman | Jaccard |", "|---|---|---|"]
        for a, b in (("remove", "evict"), ("remove_no_step0", "evict"), ("remove", "zero"), ("evict", "zero")):
            L.append(f"| {a} ↔ {b} | {ci(o.get(f'rho_{a}__{b}'))} | {ci(o.get(f'jac_{a}__{b}'))} |")
        L += ["", "نکته: در evict گامِ اول صفر گرفته می‌شود (ردیفِ prefill دست‌نخورده)، ولی در remove نه؛ سطرِ `remove_no_step0` اثرِ این تفاوت را جدا می‌کند."]
    if name == "x9" and res:
        L += [f"جفت‌ها: {res['n_pairs']}؛ جفت‌های بی‌اثر (ادامه یکسان): {res['n_trivial_pairs']}", "",
              f"ρ (همه): {ci(res['rho_all'])} — ρ (فقط ادامه‌های متفاوت): {ci(res['rho_nontrivial'])}",
              f"\nهمبستگیِ ρ با فاصلهٔ ویرایشی: {f(res['rho_vs_edit'])}", "", "| گونه | میانگین فاصلهٔ ویرایشی | ρ | Jaccard |", "|---|---|---|---|"]
        for k, s in res["by_variant"].items():
            L.append(f"| {k} | {f(s['edit_mean'])} | {f(s['rho'])} | {f(s['jac'])} |")
    if name == "div" and res:
        L += ["| جفت | توافقِ رتبهٔ روش‌ها با KL |", "|---|---|"] + [f"| {k} | {f(v)} |" for k, v in res["ranking_agreement_vs_kl"].items()]
    if name == "x5" and res:
        L += ["| بودجه | سه روشِ برتر (Jaccard) | توافق با مبنا |", "|---|---|---|"]
        for fr, t in res["top3_by_jaccard"].items():
            L.append(f"| {fr} | {'، '.join(t)} | {f(res['ranking_agreement_vs_ref'].get(fr))} |")
    if name == "x3" and res:
        L += [f"سلول‌ها: {res['n_cells']}، «قوی»: {res['n_strong']}", "", "| سقفِ طول | نرخِ «قوی» |", "|---|---|"]
        L += [f"| {k} | {f(v, 2)} |" for k, v in res["strong_rate_by_cap"].items()]
        L += ["", "| سلول | top | random | bottom | حکمِ قدیمی | حکمِ v2 |", "|---|---|---|---|---|---|"]
        for k, c in res["cells"].items():
            L.append(f"| {k} | {f(c.get('mean_top'))} | {f(c.get('mean_random'))} | {f(c.get('mean_bottom'))} | {c.get('verdict_legacy_1p5x') or c.get('verdict')} | {c.get('verdict_v2')} |")
    if name == "matrix" and res:
        for mid, mm in res["per_model"].items():
            cv = mm["criterion_validity"]
            L += [f"### {mid} (n={mm['n_items']})", "",
                  f"- روش‌های مستقل مؤثر: {mm['effective_independent_methods']}؛ جفت‌های تقریباً یکسان: {len(mm['near_duplicates'])}",
                  f"- اعتبارِ ملاکی: ρ(Spearman، ΔNLL)={f(cv.get('spearman_vs_delta_nll'))}، Kendall درون‌نمونه‌ای={ci(cv['within_item_kendall'])} → `{cv['verdict']}`", "",
                  "| روش | Spearman | Jaccard | ΔNLL (کمتر بهتر) |", "|---|---|---|---|"]
            for k, v in sorted(mm["methods"].items(), key=lambda kv: -(kv[1]["jaccard"]["mean"] if np.isfinite(kv[1]["jaccard"]["mean"]) else -1)):
                L.append(f"| {k} | {ci(v['spearman'])} | {ci(v['jaccard'])} | {ci(v['delta_nll'])} |")
            L.append("")
    if name == "surrogate" and res:
        main = res.get("rebuilt") or res.get("existing") or {}
        if main.get("models"):
            L += [f"prompt ها: {main['n_prompts']}؛ همبستگیِ oracle با جایگاه: {ci(main['oracle_vs_position'])}", "",
                  "| مدل | Spearman | Recall@K | همبستگیِ جزئی (جایگاه کنترل شد) |", "|---|---|---|---|"]
            for k, v in main["models"].items():
                L.append(f"| {k} | {ci(v['spearman'])} | {f(v['recall_at_k'])} | {ci(v['partial_spearman_given_position'])} |")
            try:
                _fig_surr(main, outdir / "fig_surrogate.png"); L += ["", "![](fig_surrogate.png)"]
            except Exception as e:                                   # noqa: BLE001
                L.append(f"(شکل ساخته نشد: {e})")
    L.append("")
    return L


def main() -> int:
    out = common.out_root()
    results = {n: common.load_result(n) for n, _ in ORDER}
    fp = next((r["fingerprint"] for r in results.values() if r), {})
    L = ["# گزارش اجرای آزمایش‌ها", "", f"- پوشهٔ خروجی: `{out}`", f"- زمان: {fp.get('time')}",
         f"- GPU: {fp.get('gpu')} · torch {fp.get('torch')} · transformers {fp.get('transformers')} · python {fp.get('python')}",
         f"- `use_cache` mode: {fp.get('FUTUREKL_USE_CACHE') or 'false'} · truncate side: {fp.get('FUTUREKL_TRUNCATE_SIDE') or 'right'} · commit: {fp.get('git_commit')}", "",
         "## خلاصه", "", "| گام | وضعیت | حکم |", "|---|---|---|"]
    synth = any(r and r.get("synthetic") for r in results.values())
    for n, t in ORDER:
        r = results[n]
        v = ((r or {}).get("result") or {}).get("verdict")
        L.append(f"| {t} | {(r or {}).get('status', 'اجرا نشده')} | {v or '—'} |")
    if synth:
        L += ["", "> ⚠️ **بخشی از این نتایج مصنوعی است (حالت FUTUREKL_FAKE).** فقط برای آزمودنِ خط لوله ساخته شده و هیچ معنای علمی ندارد."]
    x2 = (results["x2"] or {}).get("result") or {}
    if x2.get("verdict"):
        L += ["", f"### تصمیم Gate 2", "", f"{x2['gate2_recommendation']}"]
    L.append("")
    for n, t in ORDER:
        L += section(n, t, results[n], out)
    fails = []
    for n, _ in ORDER:
        ep = out / n / "errors.jsonl"
        if ep.exists():
            for line in ep.read_text(encoding="utf-8").splitlines()[:20]:
                fails.append((n, json.loads(line)))
    L += ["## خطاها", ""]
    L += ([f"- `{n}` / `{e['key']}`: {e['error']}" for n, e in fails] or ["هیچ خطایی ثبت نشده."])
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    common.write_json(out / "summary.json", {n: {"status": (r or {}).get("status"), "verdict": ((r or {}).get("result") or {}).get("verdict")}
                                             for n, r in results.items()})
    try:
        import markdown
        css = "body{font-family:Vazirmatn,Tahoma,sans-serif;direction:rtl;max-width:980px;margin:2em auto;line-height:1.9}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px}code{direction:ltr;unicode-bidi:embed}img{max-width:100%}"
        html = markdown.markdown("\n".join(L), extensions=["tables"])
        (out / "REPORT.html").write_text(f"<html dir='rtl' lang='fa'><meta charset='utf-8'><style>{css}</style><body>{html}</body></html>", encoding="utf-8")
    except Exception:
        pass
    print(f"report written: {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
