# مجموعۀ داده‌های ارزیابی Future-KL (ویژۀ پروپوزال دکتری)

این سند همه آزمایش‌های باتری ارزیابی را به منابع داده‌ای مشخص، منتشرشده و قابل ارجاع متصل می‌کند.
همه آیتم‌های واقعی **سطر‌به‌سطر** با ردیف دقیق در صفحۀ هافینگ‌فیس مطابقت داده شده‌اند (۴۰ مورد از ۴۰ مورد؛ خروجی `build_manifest.py`).
مانیفست ماشین‌خوان: `dataset_manifest.json` در همین پوشه (شامل SHA-256 متن هر پرسش، ردیف بالادست، و مشاغل مصرف‌کنندۀ هر آیتم).

## ۱) جدول ارجاع مجموعهداده‌های واقعی

| # | پایگاه داده | پیکربندی / تقسیم | کاربرد | شمار آیتم | شناسۀ ردیف‌های بالادست | ارجاع علمی |
|---|---|---|---|---|---|---|
| D1 | `mandarjoshi/trivia_qa` | rc / validation | پرسش‌وپاسار کوتاه (qa_short) | 8 | 16791، 8001، 9845، 11970، 6867، 14539، 15019، 16669 | Joshi et al., *TriviaQA*, EMNLP 2017 |
| D2 | `openai/gsm8k` | main / test | ریاضی با زنجیرۀ پاسخ (math_cot) | 8 | 292، 398، 212، 456، 393، 941، 445، 195 | Cobbe et al., arXiv:2110.14168 |
| D3 | `TIGER-Lab/MMLU-Pro` | default / test | چندگزینه‌ای ۱۰گزینه‌ای (mcq) | 8 | 5435، 2727، 8694، 7351، 2837، 2524، 11923، 10628 | Wang et al., *MMLU-Pro*, NeurIPS 2024 D&B |
| D4 | `hotpotqa/hotpot_qa` | distractor / validation | پرسش‌وپاسار چندسندی (qa_multidoc) | 8 | 1349، 1775، 4113، 2688، 5066، 1556، 3272، 6278 | Yang et al., *HotpotQA*, EMNLP 2018 |
| D5 | `HuggingFaceH4/ultrachat_200k` | default / test_sft | گفت‌وگوی چندنوبتی (multi_turn) | 8 | 19321، 9986، 4907، 16983، 11762، 19042، 3126، 11197 | Ding et al., *UltraChat*, EMNLP 2023 |
| D6 | `allenai/openbookqa` | main / test | آیتم خام مشاغل C (ناسازگاری) و E (اکتشافات): **ردیف 7** | 1 | 7 | Mihaylov et al., *OpenBookQA*, EMNLP 2018 |

نکتۀ تکرارپذیری: متن هر آیتم با همین قالب‌های مشخص ساخته شده (سؤال مستقیم؛ برای MMLU-Pro سؤال + گزینه‌های A–J؛ برای HotpotQA پیش‌متن «Answer the question using the documents» + اسناد + سؤال).
اشاریج (هش) SHA-256 هر متن در مانیفست ثبت شده است؛ هر پژوهشگر دیگری می‌تواند با همان ردیف‌ها دقیقاً همان ورودی‌ها را بازسازی کند.

## ۲) داده‌های سنتتیک (زمینۀ حقیقیِ کاملاً کنترل‌شده)

این آیتم‌ها از انتشار بیرونی نمی‌آیند؛ **پارامتر مولّد** آنها در مانیفست ثبت شده و خروجی‌شان قطعیت‌پذیر است. پروتکل‌های مشابه در ادبیات: آزمون «میخ در انبار» (Kamradt؛ همچنین RULER، NVIDIA arXiv:2404.06654) و وظیفۀ بازیابی زوج کلید–مقدار.

| رده | شمار | پارامترها | کاربرد |
|---|---|---|---|
| `synth_niah` | 25 (آرایۀ جدید) + 25 (آرایۀ قدیمی) | طول زمینه 1000/4000/8000 توکن، عمق میخ ∈ (0,1) | مشاغل A/B (با نمونه‌گیری seed) و D1/D2 |
| `synth_kv` | 25 + 25 | 90 یا 363 زوج کلید–مقدار در 2000/8000 توکن | همان |

## ۳) نگاشت دقیق مشاغل به آیتم‌ها

نمونه‌گیری در بک‌اند با `numpy.random.RandomState(seed).choice` روی ۹۰ آیتم آرایۀ `data/test_set.jsonl` انجام می‌شود (کد: `backend/app/verify.py::_suite_items` و `paper_bench.py::_suite_prompts`). بنابراین فهرست آیتم‌های هر شغل **پیش از اجرا قابل پیش‌بینی و پس از اجرا قابل بازتولید** است:

| شغل | منبع آیتم | seed | تعداد |
|---|---|---|---|
| A1–A4 (sanity، چهار مدل) | آرایۀ جدید (90 آیتم) | 42 | 38 |
| B1 (ماتریس 25 روش، Gemma-pt) | آرایۀ جدید | 11 | 12 |
| B2–B3 (ماتریس 25 روش، Qwen و Hermes) | آرایۀ جدید | 11 | 8 |
| C1–C2 (ناسازگاری remove/evict) | `openbookqa` ردیف 7 | — | 1 |
| D1 (پایداری) / D2 (بین‌مدلی) | آرایۀ قدیمی، فقط سنتتیک؛ `default_rng(0)` | 0 | 6 |
| E1 (جریان اطلاعات) | پرسش دست‌ساز با میخ «Canberra» (متن کامل در `driver.py`) | — | 1 |
| E2 (اکتشافات) | `openbookqa` ردیف 7 | — | 1 |

شش آیتم انتخابی خط D (به ترتیب اسلات): NIAH-4000 عمق 0.338 (old idx 318)، KV-8000/363 جفت (idx 323)، NIAH-1000 عمق 0.693 (idx 336)، NIAH-1000 عمق 0.793 (idx 304)، NIAH-4000 عمق 0.006 (idx 302)، KV-8000/363 جفت (idx 303).

## ۴) متن‌های ارجاع (BibTeX کلیدها)

- `joshi2017triviaqa` — TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension, EMNLP 2017.
- `cobbe2021gsm8k` — Training Verifiers to Solve Math Word Problems, arXiv:2110.14168.
- `wang2024mmlupro` — MMLU-Pro: A More Robust and Multi-Domain Benchmark for LLM Evaluation, NeurIPS 2024 Datasets & Benchmarks.
- `yang2018hotpotqa` — HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering, EMNLP 2018.
- `ding2023ultrachat` — UltraChat: The Automatic Data Pipeline for Large-scale Chat-Based Language Models, EMNLP 2023.
- `mihaylov2018openbookqa` — SUITE: A Socratic Style Reading Comprehension Dataset with Answers, EMNLP 2018.
- `nvidia2024ruler` — RULER: What's the Real Context Size of Your Long-Context Language Models?, arXiv:2404.06654 (پروتکل میخ در انبار و KV-retrieval).

پروانۀ هر مجموعهداده همان است که در صفحۀ هافینگ‌فیس آن درج شده؛ پیش از انتشار نهایی، پروانه‌ها از همان کارت‌ها بازبینی شوند.

## ۵) دو سطح ارزیابی: عمیق و گسترده (پاسخ به «چرا فقط ۸ ردیف؟»)

اوراکل این روش ذاتاً پرهزینه است: برای هر آیتم، به ازای **هر توکن** یک گذار (forward) کامل لازم است
(سازۀ پاد‌واقعیتِ علّی؛ همین گرانی دلیل ساخت روش‌های ارزان‌تر است).
بنابراین ارزیابی روی «کل» دیتاست‌های مادر (هزاران نمونه × چهار مدل × ساعت‌ها GPU) عملاً ناممکن است
و در ادبیات نیز مرسوم نیست: کارهای هم‌خانوادۀ این روش (برچسب‌گذاری علّی/تأثیرگذاری) صدها نمونه با فاصلهٔ اطمینان گزارش می‌کنند، نه کل دیتاست.
بر همین اساس باتری دو سطحی طراحی شد:

| سطح | آرایه | شمار آیتم در هر شغل | مشخصات اوراکل | هدف |
|---|---|---|---|---|
| عمیق (موج ۱) | `test_set.jsonl` (90 آیتم) | 38 (sanity) / 8–12 (بنچ) | کامل‌طول: سقف 4000 توکن، m=100 | اعتبارسنجی در بافت واقعی بلند |
| **گسترده (موج ۲)** | `test_set_wide.jsonl` (396 آیتم) | **کل هر رده: 36 واقعی + 72 سنتتیک** | سقف 1024 توکن، m=32، seed=7 | توان آماری: **۳۶ نمونه از هر دیتاست مادر، برای هر مدل** |

آرایۀ گسترده با همان سازندۀ `suite_store.build_suite(n=432)` و seed ثابت داخلی
(`Random(20261001)`) ساخته شد؛ **۱۸۰ آیتم واقعی آن (36×5) همگی سطر‌به‌سطر به ردیف هافینگ‌فیس مطابقت کردند**
(مانیفست: `dataset_manifest_wide.json`). مشاغل موج ۲:
**F**: سنجش sanity به تفکیک هر رده (14 شغل: 7 رده × مدل‌های Gemma-pt و Qwen)،
**G**: ماتریس 25 روش با n=48 (هرمس n=36) برای سه مدل.
پروانۀ اجرای موج ۲ در `logs/manifest2.json` و لاگ آن در همان `master.log` با پیشوند F/G ثبت می‌شود.

## ۶) چگونگی بازتولید این سند

```bash
cd /home/arahnema/sources/dr/futurekl/proposal_eval
../backend/.venv/bin/python build_manifest.py   # آفلاین، از کش محلی
```

خروجی: `dataset_manifest.json` (90 آیتم + 6 آیتم خط D + مطابقت بالادست + مشاغل مصرف‌کننده).
