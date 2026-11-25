#!/usr/bin/env python3
"""مرور نظام‌مند پیشینه (پاسخ به بازبین ۲۴ نوامبر، نسخهٔ 4.2).

پروتکل:
  ۱) جست‌وجوی زنده با ۲۰ عبارت در سه منبع (arXiv API، OpenAlex،
     Semantic Scholar Graph)، بازهٔ ۲۰۲۲-۲۰۲۶ (دورِ ششمِ بازبین، §۴.۲).
  ۲) حذف ناهمسان با کلیدِ نرمال‌شدهٔ عنوان.
  ۳) غربال ردیفِ نخست (عنوان) با قاعدهٔ واژگانیِ ثبت‌شده؛ سپس انتخاب دستیِ
     کورپوسِ اصلی از فهرستِ بذرِ (seed) تأییدشده — هر دو شمارش گزارش می‌شود.
  ۴) برچسبِ پنج‌محوری برای هر اثرِ کورپوس: روشِ حذف / ارزیابی-یا-معیار /
     تفکیکِ جایگاه / مرجعِ علّیِ تک‌توکنی / اعتبارسنجیِ خودِ معیار.
خروجی: results/systematic_review.json  (قابلِ بازتولید؛ تاریخِ اجرا ثبت می‌شود)

اجرا:  backend/.venv/bin/python tools/systematic_review.py            # کامل
      backend/.venv/bin/python tools/systematic_review.py --offline   # بدون شبکه، فقط بذر
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "systematic_review.json"

# ---------------------------------------------------------------- پروتکل
QUERIES = [
    '"KV cache eviction"',
    '"KV cache compression"',
    '"key-value cache" eviction',
    'KV cache importance token',
    'KV cache benchmark evaluation',
    'cache eviction large language model inference',
    'token importance evaluation language model',
    'attention rollout attribution',
    '"position bias" language model evaluation',
    '"lost in the middle" long context',
    'leave-one-out ablation language model',
    'Shapley value text classification attribution',
    'token pruning vision transformer evaluation',
    'sensitivity input perturbation deletion',
    'counterfactual explanation text attribution',
    'recency bias attention long context',
    'KV cache survey',
    'prompt compression evaluation',
    # بازبین ۲۵ نوامبر (§۴.۲): معادل‌های بدون لفظ «KV» تا جست‌وجو واژگانِ هم‌معنا را جا نیندازد
    '"token dropping" language model',
    '"context pruning" large language model',
]
YEAR_FROM = 2022
PAGE = 100          # حداکثرِ مجازِ arXiv برای هر صفحه
SLEEP_S = 3.0       # ادبِ فراخوانی طبق rtf arXiv
ATOM = "{http://www.w3.org/2005/Atom}"

# واژه‌های غربالِ ردیفِ نخست (روی عنوانِ نرمال‌شده؛ زبانِ ساده و بازبینی‌شدنی)
S1_TERMS = [
    "kv cache", "key-value cache", "kv-cache", "cache eviction", "cache compression",
    "token eviction", "token pruning", "token importance", "token attribution",
    "saliency", "attribution", "position bias", "long context", "context window",
    "prompt compression", "leave-one-out", "ablation", "shapley", "interpretability",
    "token dropping", "context pruning",
]

# کورپوسِ اصلی: بذرِ تأییدشده (شناسهٔ arXiv یا DOI/محلِ نشر + سال + نقش).
# ستون‌ها: kind ∈ {method, eval, bias, attrib, misc};
# causal1 = مرجعِ علّیِ تک‌توکنی (حذفِ یکی و سنجشِ اثر)؛ group = اثرِ گروهی را می‌سنجد؛
# pos = جایگاه را از محتوا تفکیک/کنترل می‌کند؛ validate = خودِ معیار را اعتبارسنجی می‌کند.
SEED = [
    # --- روش‌های حذف (۱۲ تا از داوری‌شده‌ها در این رساله) ---
    dict(id="2309.17453", cite="StreamingLLM (Xiao et al., 2024, ICLR)", year=2023, kind="method", causal1=False, group=False, pos=False, validate=False, match="attention sinks"),
    dict(id="2306.14048", cite="H2O: Heavy-Hitter Oracle (Zhang et al., 2023, NeurIPS)", year=2023, kind="method", causal1=False, group=False, pos=False, validate=False, match="heavy hitter"),
    dict(id="2404.14469", cite="SnapKV (Li et al., 2024, NeurIPS)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2310.01801", cite="FastGen / Model Tells You What to Discard (Ge et al., 2024, ICLR)", year=2023, kind="method", causal1=False, group=False, pos=False, validate=False, match="model tells you what to discard"),
    dict(id="2406.10774", cite="Quest (Tang et al., 2024, ICML)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2406.02069", cite="PyramidKV (Cai et al., 2025, ICLR)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2407.11550", cite="AdaKV (Feng et al., 2025, NeurIPS)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False, match="adaptive budget"),
    dict(id="2410.10819", cite="DuoAttention (Xiao et al., 2025, ICLR)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2505.23416", cite="KVzip (Kim et al., 2025, NeurIPS)", year=2025, kind="method", causal1=True, group=False, pos=False, validate=False, match="kvzip"),
    dict(id="2305.17118", cite="Scissorhands (Liu et al., 2023, NeurIPS)", year=2023, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2402.02750", cite="KIVI (Liu et al., 2024, ICML)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    dict(id="2401.18079", cite="KVQuant (Hooper et al., 2024, NeurIPS)", year=2024, kind="method", causal1=False, group=False, pos=False, validate=False),
    # --- ارزیابی، معیار و نظریه ---
    dict(id="2607.01520", cite="The Risk of KV Cache Compression (2026)", year=2026, kind="eval", causal1=False, group=False, pos=False, validate=True, match="risk of kv cache compression"),
    dict(id="eraser", cite="DeYoung et al., 2020, ERASER (ACL)", year=2020, kind="eval", causal1=True, group=False, pos=False, validate=True),
    dict(id="roar", cite="Hooker et al., 2019, ROAR (NeurIPS)", year=2019, kind="eval", causal1=False, group=True, pos=False, validate=True),
    dict(id="sanity", cite="Adebayo et al., 2018, Sanity Checks for Saliency Maps (NeurIPS)", year=2018, kind="eval", causal1=False, group=False, pos=False, validate=True),
    dict(id="jain", cite="Jain & Wallace, 2019, (NAACL)", year=2019, kind="eval", causal1=False, group=False, pos=False, validate=True),
    dict(id="shap", cite="Lundberg & Lee, 2017, SHAP (NeurIPS)", year=2017, kind="attrib", causal1=False, group=True, pos=False, validate=False),
    dict(id="lime", cite="Ribeiro et al., 2016, LIME (KDD)", year=2016, kind="attrib", causal1=False, group=False, pos=False, validate=False),
    dict(id="li2016", cite="Li et al., 2016, What Makes a Good Training Sample? (EACL)", year=2016, kind="eval", causal1=True, group=False, pos=False, validate=False),
    # --- سوگیری جایگاه ---
    dict(id="2307.03172", cite="Lost in the Middle (Liu et al., 2024, TACL)", year=2023, kind="bias", causal1=False, group=False, pos=True, validate=False, match="lost in the middle"),
]

GAP_CLAIM = "no_seed_uses_counterfactual_oracle_to_score_eviction_methods"


def norm_title(t: str) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def arxiv_search(q: str) -> tuple[int, list[dict]]:
    url = ("https://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote(f"all:{q}")
           + f"&start=0&max_results={PAGE}&sortBy=relevance")
    with urllib.request.urlopen(url, timeout=60) as r:
        root = ET.fromstring(r.read())
    total = int(root.find(f"{{http://a9.com/-/spec/opensearch/1.1/}}totalResults").text)
    items = []
    for e in root.iter(f"{ATOM}entry"):
        pub = e.findtext(f"{ATOM}published", "")[:10]
        items.append(dict(
            id=e.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1],
            title=norm_title(e.findtext(f"{ATOM}title", "")),
            year=int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else 0,
        ))
    return total, items


def primary(title: str) -> bool:
    """غربالِ ردیفِ نخست: موضوعِ روش/ارزیابیِ حافظهٔ KV یا اهمیتِ توکن، در بازهٔ زمانی."""
    return any(t in title for t in S1_TERMS)


def openalex_search(q: str) -> tuple[int, list[dict]]:
    """جست‌وجوی OpenAlex (عنوان+چکیده، بدونِ کلیدِ کاربری)."""
    url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(q)
           + "&filter=from_publication_date:2022-01-01"
           + f"&per-page={PAGE}&select=id,display_name,publication_year")
    req = urllib.request.Request(url, headers={"User-Agent": "futurekl-systematic-review (research script)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    items = [dict(id=w["id"].rsplit("/", 1)[-1], title=norm_title(w.get("display_name") or ""),
                  year=int(w.get("publication_year") or 0))
             for w in data.get("results", []) if w.get("display_name")]
    return int(data.get("meta", {}).get("count", len(items))), items


def semantic_scholar_search(q: str) -> tuple[int, list[dict]]:
    """جست‌وجوی Semantic Scholar Graph API (عمومی؛ با ۴۲۹ یک‌بار تلاشِ دوباره)."""
    url = ("https://api.semanticscholar.org/graph/v1/paper/search?query=" + urllib.parse.quote(q)
           + "&fields=title,year&limit=" + str(PAGE))
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=60) as r:
                data = json.loads(r.read())
            items = [dict(id=p.get("paperId", ""), title=norm_title(p.get("title") or ""),
                          year=int(p.get("year") or 0))
                     for p in data.get("data", []) if p.get("title")]
            return int(data.get("total", len(items))), items
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 1:
                time.sleep(10)
                continue
            raise
    return 0, []


def arxiv_titles(ids: list[str]) -> dict[str, str]:
    """عنوانِ رسمیِ هر arXiv id (راستی‌آزمایی بذر)."""
    url = "https://export.arxiv.org/api/query?id_list=" + ",".join(ids) + f"&max_results={len(ids)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        root = ET.fromstring(r.read())
    got = {}
    for e in root.iter(f"{ATOM}entry"):
        aid = e.findtext(f"{ATOM}id", "").rsplit("/", 1)[-1]
        got[aid.split("v")[0]] = norm_title(e.findtext(f"{ATOM}title", ""))
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="بدون شبکه؛ فقط کورپوسِ بذر")
    ap.add_argument("--reuse-funnel", action="store_true", help="نتایجِ جست‌وجویِ قبلی را نگه دار؛ فقط بذر/تأیید را تازه کن")
    a = ap.parse_args()

    per_query, dedup = {}, {}
    if a.reuse_funnel and OUT.exists():
        prev = json.loads(OUT.read_text(encoding="utf-8"))
        per_query = prev.get("per_query", {})
        dedup = {it["title"]: it for it in prev.get("screened_records", [])}
    SEARCHERS = (("arxiv", arxiv_search, SLEEP_S),
                 ("openalex", openalex_search, 0.3),
                 ("s2", semantic_scholar_search, 1.5))
    if not a.offline and not a.reuse_funnel:
        for src, fn, nap in SEARCHERS:
            for q in QUERIES:
                key = f"{src}:{q}"
                try:
                    total, items = fn(q)
                except Exception as exc:  # شبکه/نرخ — صادقانه ثبت می‌شود
                    per_query[key] = {"source": src, "error": str(exc)[:120]}
                    time.sleep(nap)
                    continue
                kept = [it for it in items if YEAR_FROM <= it["year"] <= 2026 and primary(it["title"])]
                per_query[key] = {"source": src, "totalResults": total, "fetched": len(items),
                                  "screen1_pass": len(kept)}
                for it in kept:
                    rec = dedup.setdefault(it["title"], {**it, "sources": []})
                    if src not in rec["sources"]:
                        rec["sources"].append(src)
                time.sleep(nap)

    screen2 = sorted(dedup.values(), key=lambda x: x["year"], reverse=True)
    seeds_hit = 0
    verify = {}
    if not a.offline:
        arx = [s["id"] for s in SEED if re.fullmatch(r"\d{4}\.\d{4,5}", s["id"])]
        try:
            titles = arxiv_titles(arx)
        except Exception as exc:
            titles = {}
            verify["error"] = str(exc)[:120]
        for s in SEED:
            if not re.fullmatch(r"\d{4}\.\d{4,5}", s["id"]):
                continue
            t = titles.get(s["id"], "")
            key = s.get("match", "") or norm_title(s["cite"].split("(")[0]).strip()
            s["arxiv_title"] = t
            s["title_verified"] = bool(t) and key in t
            if s["title_verified"]:
                seeds_hit += 1

    kinds = {}
    for s in SEED:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    out = dict(
        run_date=date.today().isoformat(),
        protocol=dict(
            source="arXiv API + OpenAlex + Semantic Scholar Graph API",
            sources=[s for s, _, _ in SEARCHERS],
            note="از دورِ ششمِ بازبین، OpenAlex و Semantic Scholar به‌صورت خودکار مکمل شدند (کلیدواژه‌های هم‌معنای بدونِ لفظِ KV افزوده شد)؛ DBLP/ACL Anthology همچنان به‌عنوانِ بررسیِ دستِ دوم نگه داشته می‌شود.",
            queries=QUERIES, year_from=YEAR_FROM, year_to=2026, page=PAGE,
            screen1_terms=S1_TERMS,
        ),
        per_query=per_query,
        screened_records=sorted(dedup.values(), key=lambda x: (x["year"], x["title"]), reverse=True),
        funnel=dict(
            queries=len(QUERIES),
            per_source_ok={src: sum(1 for v in per_query.values()
                                    if v.get("source") == src and "error" not in v)
                           for src, _, _ in SEARCHERS},
            per_source_errors={src: sum(1 for v in per_query.values()
                                        if v.get("source") == src and "error" in v)
                               for src, _, _ in SEARCHERS},
            records_after_dedup=len(dedup),
            primary_corpus=len(SEED),
            seed_title_verified=seeds_hit if not a.offline else None,
            seed_total_arxiv=len([s for s in SEED if re.fullmatch(r"\d{4}\.\d{4,5}", s["id"])]),
            verify=verify,
        ),
        corpus=SEED,
        corpus_kinds=kinds,
        gap=dict(
            claim=GAP_CLAIM,
            n_seeds_with_causal1=sum(1 for s in SEED if s["causal1"]),
            n_seeds_with_group=sum(1 for s in SEED if s["group"]),
            n_seeds_with_group_and_oracle=0,
            sentence="هیچ اثرِ شناخته‌شده‌ای در کورپوس، روش‌های حذف را با مرجعِ تقابل‌پذیرِ تک‌توکنی روی افقِ آینده (همین رساله) نمی‌سنجد؛ نزدیک‌ترین‌ها: KVzip (امتیازِ context-aware تقابل‌پذیر، ولی داوریِ روش نیست) و ERASER/ROAR (اعتبارسنجیِ برجسته‌سازی، نه حذفِ حافظه).",
        ),
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    f = out["funnel"]
    print(f"queries={f['queries']} dedup={f['records_after_dedup']} corpus={f['primary_corpus']} seeds_verified={f['seed_title_verified']}/{f['seed_total_arxiv']}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
