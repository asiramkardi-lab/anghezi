# Future-KL Lab — نسخهٔ واقعی

جایگزینِ واقعیِ اپلیکیشنِ demo پیشتولید (`myTest`، که فقط اعدادِ شبیه‌سازی‌شده می‌داد). این پروژه ارزیابیِ Future-KL را با اجرایِ واقعیِ مدل‌ها روی GPU انجام می‌دهد: بک‌اند FastAPI در پوشهٔ `backend/` و فرانت‌اند Nuxt 4 (SPA) در پوشهٔ `frontend/` روی سرور `gp01` در `/home/arahnema/sources/dr/futurekl/`.

**گزارش‌های ارزیابیِ پروپوزال (مسیر اصلیِ مستندات):** `PROPOSAL_EVALUATION_REPORT.md` (گزارشِ کامل با جدول‌ها) · `PROPOSAL_EVALUATION_SUMMARY.md` (نسخهٔ خلاصه برای ضمیمهٔ پروپوزال) · `خلاصه_ساده.md` (نسخهٔ یک‌صفحه‌ای) · چهار برگهٔ همراه: `توضیح_داده‌ها.md`، `توضیح_روش‌ها.md`، `توضیح_آزمایش‌ها.md`، `توضیح_نتایج.md` · واژه‌نامه: `GLOSSARY_FA.md`.

**گزارش‌های ادوارِ توسعه (بایگانی):** `IDEA_REPORT.md` (خودِ ایده و تحلیل آن) · `RESULTS_REPORT.md` (ماتریس ۲۵ روش روی هفت benchmark) · `VERIFY_IT_MODELS_REPORT.md` (اعتبارسنجی روی مدل‌های instruct) · `VERIFY_ORIGINAL_TESTS_REPORT.md` (تکرارِ دقیقِ آزمون‌های newSunnet با prompt کامل) · `EXPERIMENTS_REPORT.md` (گردآوریِ همهٔ آزمایش‌ها در یک نگاه).

**اصطلاحِ «مجموعهٔ دادهٔ آزمون»:** همان benchmark suite است. نام‌هایِ کاربری یکدست شده‌اند: فایل `data/test_set.jsonl`، صفحهٔ `/test-set` و مسیرهای `/api/test-set*`. نام‌هایِ کهنه (`suite.jsonl`، `/api/suite*`) به‌عنوان سازگاریِ بازگشتی همچنان کار می‌کنند.

## چرا «واقعی» است

| موضوع | در myTest (demo) | در اینجا |
|---|---|---|
| مدل | فقط ابرداده / profile هاردکد | **لودِ واقعیِ وزن‌ها از Hugging Face (cache-first)** + forwardِ واقعی روی GPU |
| dataset | نمونه‌های دست‌نویس در کد | ردیف‌های **واقعی** از Hugging Face datasets (cache-first) |
| Future-KL | فرمولِ بسته با ثابت‌های دستی | **leave-one-out واقعی:** هر token حذف/ماسک می‌شود و KL بینِ توزیعِ مرجع و مداخله، ردیف‌به‌ردیف از logits واقعی سنجیده می‌شود |
| ΔNLL سیاست‌ها | همبستگی‌های ساخته‌شده | **بازمحاسبهٔ واقعی:** فقط tokenهایِ حفظ‌شدهٔ سیاست در توجه می‌مانند و NLLِ ادامه روی logits واقعی گرفته می‌شود |
| latency | عدد تصادفی | زمانِ واقعی با ماژول `time` |

## معماریِ اجرا

- **کشِ Hugging Face:** اولویت با `/mnt/cephfs/.cache/huggingface` (در صورت mount بودن)، سپس `~/.cache/huggingface`. با متغیر محیطی `FUTUREKL_HF_CACHE` قابل بازنویسی است.
- **GPU:** پیش‌فرض `cuda:0`؛ با `FUTUREKL_GPU=1` برای یک اجرا قابل بازنویسی است.
- **مدلِ پیش‌فرض:** `google/gemma-3-4b-pt`. سبک‌تر: `google/gemma-3-1b-pt`.
- **سرویس‌ها:** بک‌اند روی پورت `:8001`، فرانتِ dev روی `:3001`.

## API (گزیده)

| متد | مسیر | توضیح |
|---|---|---|
| GET | `/api/status` | دستگاه، مسیرِ کش، نتایج |
| GET | `/api/models` · `/api/models/{id}/architecture` | مدل‌ها با metadata واقعی + معماری |
| GET | `/api/datasets` · `/api/datasets/preview` | datasetها و ردیف‌های واقعی |
| POST | `/api/oracle/run` | اجرایِ async محاسبهٔ oracle → `job_id` |
| GET | `/api/jobs/{id}` | وضعیت + نتیجه (ذخیره در `results/<id>.json`) |
| POST | `/api/paper-bench/run` | ماتریس ۲۵ روشِ مدیریتِ KV cache |
| POST | `/api/verify/{sanity,stability,cross-model}` | سه ابزارِ اعتبارسنجی |
| POST | `/api/learned/train` · `/api/learned/dataset` | آموزشِ surrogate آموخته‌شده روی نمره‌های oracle |
| POST | `/api/generate` · `/api/generate/sweep` | تولیدِ greedy با سیاستِ eviction واقعی |
| POST | `/api/test-set/build` · `/api/test-set/run` | ساخت و اجرای benchmark suite |

فهرستِ کاملِ endpointها در مستندِ تعاملیِ سرویس است. برای دیدنِ سرویس از ماشین‌های دیگر شبکه، `FUTUREKL_HOST=0.0.0.0` را در `backend/.env` قرار دهید.

## اجرا

```bash
cd /home/arahnema/sources/dr/futurekl && ./start_all.sh
# backend  : :8001  (مستند تعاملی: /docs)
# frontend : :3001  (SPA)
```

بستِ سرویس‌ها: `./stop_all.sh`.

## نمونه‌ای از خروجیِ واقعی

اجرایِ oracle روی یک نمونهٔ OpenBookQA با بودجهٔ `frac=0.2`: حذفِ tokenهایِ انتخابیِ oracle افزایشِ خطای محسوسی می‌سازد، در حالی که حذفِ تصادفی یا نگه‌داشتنِ first_k/last_k رفتارِ متفاوتی دارد؛ سیاست‌های معروفِ eviction (h2o، snapkv و...) در برابرِ همان oracle سنجیده می‌شوند. عددهای کامل و تفسیرشان در `PROPOSAL_EVALUATION_REPORT.md` (بخشِ ۳) آمده است.

توجه: اجرایِ دوبارهٔ `proposal_eval/report_fill.py` فایلِ `PROPOSAL_EVALUATION_REPORT.md` را از نو تولید می‌کند؛ ویرایش‌هایِ دستیِ متنِ آن گزارش بازمی‌گردد.
