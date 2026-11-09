#!/usr/bin/env python3
"""Fill PROPOSAL_EVALUATION_REPORT.md tables from summary3.json + D-lane CSVs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REP = HERE.parent / "PROPOSAL_EVALUATION_REPORT.md"
S = json.loads((HERE / "summary3.json").read_text(encoding="utf-8"))
D_RAW = Path("/home/arahnema/sources/dr/old/newSunnet/newSunnet_verify/raw")

MODEL_FA = {"google/gemma-3-4b-pt": "جمَ-۴B پایه",
            "google/gemma-3-4b-it": "جمَ-۴B گفت‌وگو",
            "Qwen/Qwen2.5-3B-Instruct": "کیو‌ون-۲.۵-۳B",
            "NousResearch/Hermes-3-Llama-3.1-8B": "هرمس-۳ (لاما-۸B)"}
CAT_FA = {"qa_short": "پرسش‌وپاسخ کوتاه", "math_cot": "ریاضی گام‌به‌گام",
          "mcq": "چهارگزینه‌ای", "qa_multidoc": "پرسش‌وپاسخ چندنوابه",
          "multi_turn": "گفت‌وگوی چندنوبتی", "synth_niah": "سوزن در انبار (NIAH)",
          "synth_kv": "بازیابی جفت کلید-مقدار"}
VERDICT_FA = {"strong": "قوی", "weak": "ضعیف", "none": "بی‌اثر"}


def sanity_table(tags: list[str]) -> str:
    out = ["| مدل | دسته | نمونه | ΔNLL مهم | ΔNLL تصادفی | ΔNLL بی‌اهمیت | پیروزی/کل (مهم↔تصادفی) | p ویلفاکسون | قضاوت |",
           "|---|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        r = S["sanity"].get(tag)
        if not r or "_error" in r:
            out.append(f"| {tag} | — | — | — | — | — | — | — | ناموفق |")
            continue
        pr = r["pairs"].get("top_vs_random", {})
        cat = CAT_FA.get(r["category"] or "", r["category"] or "همه")
        out.append(f"| {MODEL_FA.get(r['model'], r['model'])} | {cat} | {r['n_items']} "
                   f"| {r['top']['mean']:.3f} | {r['random']['mean']:.3f} "
                   f"| {r['bottom']['mean']:.3f} | {pr.get('wins','?')}/{pr.get('n','?')} "
                   f"| {pr.get('wilcoxon_p_greater','?')} | {VERDICT_FA.get(r['verdict'], r['verdict'])} |")
    return "\n".join(out)


def bench_table(tags: list[str], top: int = 8) -> str:
    out = ["| روش | منبع | اسپیرمن | کایجندال | یادآوری-K | ΔNLL واقعی | ژاکار اوراکل |",
           "|---|---|---|---|---|---|---|"]
    for tag in tags:
        b = S["paper_bench"].get(tag)
        if not b or "_error" in b:
            continue
        ms = sorted((m for m in b["methods"] if m["spearman"] is not None),
                    key=lambda m: -m["spearman"])[:top]
        out.append(f"| **{tag}** ({MODEL_FA.get(b['model'], b['model'])}، "
                   f"{b['n_items_ok']} نمونه) | | | | | | |")
        for m in ms:
            src = (m.get("source") or "").split(",")[0][:48]
            out.append(f"| {m['method']} | {src} | {m['spearman']:.3f} "
                       f"| {m['kendall']:.3f} | {m['recall_at_k']:.3f} "
                       f"| {m['delta_nll_mean']:.3f} | {m['jaccard_oracle']:.3f} |")
    return "\n".join(out)


def deep_table() -> str:
    out = ["| آزمون | نتیجه |", "|---|---|"]
    st = list(csv.DictReader(open(D_RAW / "stability_it_full" / "stability.csv")))
    sp = [float(r["spearman_greedy_sampled"]) for r in st]
    spg = [float(r["spearman_greedy_gold"]) for r in st]
    out.append(f"| پایداری پاسخ (D3، ۶ پیش‌متن ۴ تا ۹٫۲ هزارتوکنی، مدل گفت‌وگو) | "
               f"میانگین اسپیرمن بین رتبه‌بندیِ پاسخِ حریصانه و نمونه‌بردارى: **{sum(sp)/len(sp):.3f}**؛ "
               f"با پاسخ طلایی: **{sum(spg)/len(spg):.3f}** |")
    cr = list(csv.DictReader(open(D_RAW / "cross_model_full" / "cross_model.csv")))
    spc = [float(r["spearman"]) for r in cr]
    jac = [float(r["jaccard"]) for r in cr]
    out.append(f"| همسانی بین‌مدلی (D3، جمَ پایه در برابر گفت‌وگو) | "
               f"میانگین اسپیرمن رتبه‌بندی اهمیت بین دو مدل: **{sum(spc)/len(spc):.3f}** "
               f"(کمینه {min(spc):.3f})؛ ژاکار میانگین {sum(jac)/len(jac):.3f} |")
    return "\n".join(out)


def c3_table() -> str:
    out = ["| مدل | نمونه | بودجه | همپوشانی H2O با اوراکل | همپوشانی SnapKV با اوراکل |",
           "|---|---|---|---|---|"]
    for tag, fa in (("C3_mismatch_qwen", "کیو‌ون-۲.۵-۳B"),
                    ("C3_mismatch_hermes", "هرمس-۳ (لاما-۸B)")):
        mm = S["mismatch"].get(tag)
        if not mm or "_error" in mm:
            continue
        fo = mm.get("faceoff") or {}
        bl = {b["method"]: b for b in fo.get("baselines", [])}
        h2o = bl.get("h2o", {}).get("overlap", "?")
        snap = bl.get("snapkv", {}).get("overlap", "?")
        out.append(f"| {fa} | ردیف ۷ تست openbookqa ({mm.get('N')} توکن) "
                   f"| {mm.get('retained_count')} حفظ‌شده از بودجه "
                   f"{mm.get('budget_ratio'):.0%} | {h2o} | {snap} |")
    return "\n".join(out)


def flow_table() -> str:
    f = S["flow"].get("E3_flow")
    if not f or "_error" in f:
        return "| — | ناموفق |"
    toks = [t if isinstance(t, str) else t.get("text", "") for t in f["tokens"]]
    needle_idx = [i for i, t in enumerate(toks) if t.strip() == "Canberra"]
    rows = ["| روش | ΔNLL بودجه‌ریزی | بهترین رتبه سوزن (از ۹۹) | سوزن‌های حفظ‌شده از ۱۲ |",
            "|---|---|---|---|"]
    keep_info = []
    for m in f["methods"]:
        imp = m.get("imp")
        if not imp:
            continue
        order = sorted(range(len(imp)), key=lambda i: -imp[i])
        rank_of = {i: r + 1 for r, i in enumerate(order)}
        best = min((rank_of[i] for i in needle_idx), default=0)
        budget = max(1, round(len(imp) * f["frac"]))
        kept = sorted(rank_of[i] for i in needle_idx)
        n_kept = sum(1 for r in kept if r <= budget)
        name = m["method"]
        if name == "future_kl":
            name = "**اوراکل Future-KL**"
        rows.append(f"| {name} | {m.get('delta_nll')} | {best} | {n_kept}/12 |")
        keep_info.append((m["method"], n_kept))
    return "\n".join(rows)


def insights_text() -> str:
    ins = S["insights"].get("E3_insights")
    if not ins or "_error" in ins:
        return "آزمون شکست خورد."
    corrs = {c["feature"]: c for c in ins.get("correlations", [])}
    parts = []
    for feat, fa in (("position", "موقعیت در پیش‌متن"),
                     ("cosine_to_last_token", "شباهت به توکن آخر"),
                     ("token_length", "طول توکن")):
        c = corrs.get(feat)
        if c:
            parts.append(f"همبستگی اهمیت با {fa}: {c['corr']:+.2f} (p={c['p']:.3g})")
    return "؛ ".join(parts) + "."


def main() -> None:
    text = REP.read_text(encoding="utf-8")
    wide_tags = [t for t in S["sanity"] if t.startswith("F3_")]
    wide_tags.sort(key=lambda t: (t.split("_")[1], t))
    deep_tags = [t for t in S["sanity"] if t.startswith("A3_")]
    deep_tags.sort()
    text = text.replace("<!--TABLE_F3-->", sanity_table(wide_tags))
    text = text.replace("<!--TABLE_G3-->",
                        bench_table(["G3_pbw_gemma-3-4b-pt",
                                     "G3_pbw_Qwen2.5-3B-Instruct",
                                     "G3_pbw_Hermes-3-Llama-3.1-8B"]))
    text = text.replace("<!--TABLE_DEEP-->",
                        sanity_table(deep_tags) + "\n\n" + deep_table() + "\n\n"
                        + bench_table(["B3_pb_gpt", "B3_pb_qwen", "B3_pb_hermes"], top=5))
    text = text.replace("<!--TABLE_C3-->",
                        c3_table() + "\n\n**ردیابی سوزن (E3):**\n\n" + flow_table()
                        + "\n\n**کو‌وش‌های سطحی (E3):** " + insights_text())
    text = text.replace("> نسخهٔ حاضر: پیش‌نویس ساختار — بخش‌های عددی پس از پایان کامل باتری پر می‌شوند.",
                        "> نسخهٔ نهایی: ۱۳۸۵/۰۸/۱۸ — باتری کامل (۳۰ آزمون) در دو نشست اجرا، "
                        "تجمیع خودکار از `summary3.json`.")
    REP.write_text(text, encoding="utf-8")
    print(f"report filled: {REP} ({REP.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
