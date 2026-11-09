# SPEC — canonical rules for rewriting every Future-KL document

These rules are mandatory for every rewritten file. Violations are defects.

## R1 — Latin terms verbatim (never translated, never transliterated)
Every established technical term must appear in its original Latin form, in Latin
script, exactly as the literature writes it. Persian prose surrounds it; the term
itself is never translated into Persian and never written in Persian script.

### Forbidden Persian forms → required Latin form
| forbidden (translate/transliterate) | required, verbatim |
|---|---|
| اوراکل، معیارِ مرجعِ ما، استانداردِ ما | `oracle` |
| واژه (when meaning model input unit) | `token` |
| متن (when meaning the model input) | `prompt` |
| پاسخ / جواب / خروجیِ مدل | `output` |
| حافظهٔ کاری / حافظهٔ کلید-مقدار | `KV cache` |
| توجه | `attention` |
| توکن‌های لنگر / توکن‌های ثابتِ نخستین | `sink tokens` |
| پنجرهٔ مشاهده | `observation window` |
| نگه‌داشتن / حذفِ توکن | `keep` / `evict` |
| میزان افزایش خطای پاسخ | `ΔNLL` |
| ویلفاکسون / آزمونِ رتبهٔ نشانه‌ای | `Wilcoxon signed-rank test` |
| اسپیرمن | `Spearman correlation` |
| کایجندال | `Kendall tau` |
| ژاکار | `Jaccard index` |
| یادآوری-K | `Recall@K` |
| سوزن در انبارِ کاه | `needle-in-a-haystack` |
| همبستگیِ رتبه‌ای | `rank correlation` |
| آستانهٔ معنا / سطحِ معنا | `significance level` |
| بسامدِ فراوانی | `frequency` |
| فشرده‌سازیِ حافظه | `KV cache compression` |
| روش‌هایِ مقایسه / روش‌هایِ رقیب | `baseline methods` |
| مدلِ پایه / مدلِ گفت‌وگو | `base model` / `instruction-tuned model` |
| چگالیِ احتمال / آنتروپی | `probability density` / `entropy` |
| تابعِ زیان / آنتروپیِ واگرایی | `divergence` |
| لایه / سرِ توجه | `layer` / `attention head` |
| جایگاه / اندیسِ توکن | `position` |
| بودجهٔ حافظه | `budget` |
| نرخِ فشرده‌سازی | `compression ratio` |
| آزمونِ سلامت | `sanity check` |
| تکرارِپذیری | `reproducibility` |
| دادهٔ آزمون / مجموعهٔ آزمون | `test set` |
| نمونه | `sample` |
| مقیاس‌دهیِ مجدد / نرمال‌سازی | `min-max normalization` |
| بردارِ ویژگی | `feature vector` |

Keep verbatim as already-Latin terms: `Future-KL`, `token-level`, `leave-one-out`,
`ablation`, `mask`, `causal mask`, `greedy decoding`, `perplexity`, `benchmark`,
`oracle`, `ΔNLL`, `p-value`, `Spearman correlation`, `Kendall tau`, `Jaccard index`,
`Recall@K`, `needle-in-a-haystack`, `KV cache`, `attention`, `sink tokens`,
`observation window`, `budget`, `keep`/`evict`, `prompt`, `output`, `Gemma`,
`gemma-3-1b-pt`, `gemma-3-1b-it`, `Qwen`, `Hermes`, `Llama`, `FastAPI`, `Nuxt`,
`PyTorch`, `transformers`, `CUDA`, `GPU`, `HTTP`, `API`, `JSON`, `POST`/`GET`,
`Hugging Face`, `RAG`, `GSM8K`, `MMLU`, `LongBench`, `MTOB`, `NIAH` (as acronym of
`needle-in-a-haystack`).

Method names stay exactly as the code registers them: `h2o`, `snapkv`, `quest`,
`sparq`, `duo_attention`, `rocketkv`, `fastgen`, `kvzip`, `lukv`, `pyramidkv`,
`adakv`, `kivi`, `kvquant`, `palu`, `rdkv`, `foresightkv`, `kvpop`, `random`,
`first_k`, `last_k`, `streaming_llm`, `full_kv`.

### First-mention discipline
On first appearance in a document, write the Latin term followed by a short Persian
definition in parentheses, then use only the Latin form afterwards. Example:
`oracle (استانداردِ مرجعی که سایر روش‌ها با آن سنجیده می‌شوند)`.

## R2 — Register: formal written Persian only
Colloquial, conversational, or journalistic phrasing is prohibited.

### Forbidden → required
| forbidden | required |
|---|---|
| این‌جا، آن‌جا، کجا | اینجا / در این گزارش، در آن بخش |
| هست / هستند (as copula at clause end) | است / هستند — or drop the copula |
| چیزی عوض نمی‌شود | هیچ تغییری ایجاد نمی‌شود |
| چه گفتند / چه می‌گوید | چه نتیجه‌ای داد / نشان می‌دهد |
| سخنِ آخر / حرفِ آخر | نتیجه‌گیری |
| باید صادقانه گفت | لازم است ذکر شود |
| نمی‌توان ادعا کرد | قابل استناد نیست / تعمیم آن ممکن نیست |
| بهتر است | توصیه می‌شود |
| ما دیدیم که | مشاهده شد که |
| خیلی / خیلی زیاد / حسابی / به‌شدت زیاد | بسیار / به‌طور محسوس |
| سرِ / روِ / پیشِ | بالای / روی / نزد |
| یکم / کمی / یه‌کم | اندکی / مقداری |
| درمی‌یابد / فهمیدن | دریافت / تشخیص |
| هرچه …، … | هرچه … آنگاه … |
| بگویید / ببینید / بزنید (imperative to reader) | impersonal: با انتخابِ … مشاهده می‌شود |
| گام / قدم (for pipeline stage) | مرحله |
| چیستی / چگونگیِ خام | تبیینِ |
| کار می‌کند / جواب می‌دهد | مؤثر است / نتیجه می‌دهد |
| عددِ خام | مقدارِ ثبت‌شده |
| ردیف / جدولِ گردِ هم‌آمده | جدولِ تجمیعی |
| خلاصه‌سازیِ خودکار (pejorative tone) | تولیدِ خودکار از داده‌های خام |

Additional register rules:
- No rhetorical questions except where the document is explicitly posing the research
  question, and then in formal form («پرسشِ اصلی این است که …»).
- No first-person plural narration of author activity («ما اجرا کردیم» → «اجرا شد»).
- No em-dash asides used as filler; use a subordinate clause or a new sentence.
- No intensifier stacking («بسیار بسیار»), no exclamation marks, no emoji.
- Every claim about a result must state its measurement basis (which test, which
  dataset, which model) — never a bare qualitative assertion.

## R3 — Completeness and precision
- Preserve every fact, table row, numeric value, method name, model name, file path,
  command, endpoint, and citation present in the original. Nothing may be dropped,
  summarised away, or "cleaned up" into vagueness.
- No number may be altered, rounded differently, or invented. If the original states
  `p=0.0001`, the rewrite states `p=0.0001`.
- Add no new factual claims, no new results, no new comparisons.
- Where the original is genuinely incomplete or ambiguous, keep the statement and add
  a clearly marked note: `> **تبیینِ ضروری:** …` explaining what is unverified.
- Keep every cross-reference to other files (`see RESULTS_REPORT.md`) and code
  identifiers (`proposal_eval/summary3.json`, `run_evict`, `/api/flow/run`).

## R4 — Numbers and typography
- All numeric values, identifiers, thresholds, section numbers and heading numbering
  use Latin (ASCII) digits: `30 experiments`, `p=0.0001`, `## 2.1`.
- Decimal separator is `.`; thousands separator is `,` where the original used one.
- Percentage uses `%` immediately after the number: `20%`.
- Keep `ΔNLL` with the Greek delta.
- Persian punctuation (`،`, `؛`, `«»`) for Persian prose; Latin punctuation inside code,
  paths, and numeric expressions.
- Markdown tables for any matrix of values; fenced code blocks for commands, paths,
  formulas. Keep LaTeX in `$$…$$` for display math.

## R5 — Structure
- Each document starts with `# Title`, then a blockquote metadata line stating:
  document purpose, data provenance (source files / job records), and version date.
- Then a `## 1. Scope` (دامنه و کاربرد این سند) section stating exactly what the
  document covers and which document covers what it does not.
- Then numbered sections (`## 1.`, `### 1.1`) in logical order: definitions →
  method → data → procedure → results → limitations → reproduction.
- Every results section ends with an explicit `### محدودیت‌ها` (limitations) block
  when the original recorded any limitation. Limitations are never softened.
- Cross-references between docs by exact filename in backticks.

## R6 — Deliverable discipline
- Output a complete, standalone `.md` file — no placeholder text, no `TODO`, no
  `…`, no "بقیهٔ جدول مشابه است".
- Table row count must equal the original's row count.
- Do not rename files. Preserve the exact original filename (Persian names included).
- Do not touch any non-documentation file.
