# Future-KL Lab — نسخهٔ واقعی

> **هدفِ سند:** معرفیِ اپلیکیشن واقعیِ Future-KL Lab که جایگزینِ اپلیکیشنِ دموی `myTest` شده است؛ شاملِ معماری، مسیرهای API و دستورهای اجرا.
> **تأییدِ منشأِ داده:** مطالب از کد و پیکربندیِ مخزن در `/home/arahnema/sources/dr/futurekl/` استخراج شده و اعدادِ نمونه از اجرای واقعی روی دادهٔ OpenBookQA (ردیف 276) ثبت شده‌اند.
> **تاریخِ نسخه:** 2026-11-09

## 1. دامنه و کاربرد این سند

این سند جایگزینیِ واقعی را توضیح می‌دهد که به‌جای اپلیکیشنِ دموی `myTest` (که فقط اعدادِ شبیه‌سازی‌شده ارائه می‌داد) ساخته شده است؛ معماری، مسیرهای API و شیوهٔ اجرای سامانه را پوشش می‌دهد. شرحِ کاملِ ایده و تحلیلِ آن در `IDEA_REPORT.md` · عدد و جدولِ `benchmark` و اعتبارسنجی‌ها در `RESULTS_REPORT.md` · جمع‌بندیِ ارزیابی روی مدل‌های مختلفِ `instruction-tuned` (it) در `VERIFY_IT_MODELS_REPORT.md` · تکرارِ دقیقِ آزمون‌هایِ اصلیِ newSunnet با `prompt`ِ کامل (38/38 سبز روی هر سه خانواده) در `VERIFY_ORIGINAL_TESTS_REPORT.md` · گردآوریِ نتایجِ همهٔ آزمایش‌ها در یک نگاه در `EXPERIMENTS_REPORT.md` آمده است.

## 2. یکدست‌سازیِ نام‌ها

آنچه در متون و رابطِ کاربری «مجموعهٔ دادهٔ آزمون» خوانده می‌شود، همان `benchmark suite` است. نام‌های کاربری یکدست شده‌اند: فایلِ `data/test_set.jsonl`، صفحهٔ `/test-set` و مسیرهای `/api/test-set*`. نام‌های کهنه (`suite.jsonl`، `/api/suite*`) به‌عنوانِ سازگاریِ بازگشتی همچنان پشتیبانی می‌شوند.

## 3. چرا «واقعی» است

| موضوع | در myTest (دمو) | در این نسخه |
|---|---|---|
| مدل | فقط ابرداده / پروفایلِ hard-coded | **لودِ واقعیِ وزن‌ها** از Hugging Face (cache-first) + forwardِ واقعی روی GPU |
| dataset | نمونه‌هایِ دستیِ درج‌شده در کد | ردیف‌های **واقعی** از Hugging Face datasets (cache-first) |
| Future-KL | فرمولِ بسته با ثابت‌هایِ دستی (`0.0028 + …`) | **leave-one-outِ واقعی**: هر `token` حذف/mask می‌شود و KL بین توزیعِ مرجع و مداخله، ردیف‌به‌ردیف از logitsِ واقعی سنجیده می‌شود |
| ΔNLL سیاست‌ها | همبستگی‌هایِ ساخته‌شده | **بازمحاسبهٔ واقعی:** فقط `token`های حفظ‌شده‌ی سیاست در `attention` می‌مانند و NLL ادامه روی logitsِ واقعی گرفته می‌شود |
| latency | `Math.random()*8` | زمانِ واقعی توسط `time` |
| Gemini | نصب‌شده ولی استفاده‌نشده | حذف شده (بی‌ربط) |

## 4. معماری اجرا

معماری کلی: بک‌اند Python مبتنی بر **FastAPI** + فرانت‌اند **Nuxt 4** (SPA)؛ روی gp01 در `/home/arahnema/sources/dr/futurekl/`.

- **کشِ Hugging Face:** اولویت با `/mnt/cephfs/.cache/huggingface` (اگر mount باشد) و سپس `~/.cache/huggingface`. با متغیرِ محیطیِ `FUTUREKL_HF_CACHE` قابلِ بازنویسی است.
- **GPU:** پیش‌فرض `cuda:0` (قابلِ انتخاب؛ با `FUTUREKL_GPU=1` برای یک اجرا بازنویسی می‌شود).
- **مدلِ پیش‌فرض:** `google/gemma-3-4b-pt`. سریع‌تر: `google/gemma-3-1b-pt`.
- **سرویس‌ها:** بک‌اند روی `:8001`، فرانتِ توسعه روی `:3001`.

## 5. API

| روش | مسیر | توضیح |
|---|---|---|
| GET | `/api/status` | دستگاه، مسیرِ کش، نتایج |
| GET | `/api/models` | مدل‌ها (کش + metadataِ واقعی) |
| GET | `/api/datasets` | datasetها (واقعی) |
| GET | `/api/datasets/preview?dataset=..&split=..` | ردیف‌های واقعی (کش/سرورِ Hugging Face) |
| POST | `/api/oracle/run` | اجرای asyncِ `oracle` (استانداردِ مرجعی که سایر روش‌ها با آن سنجیده می‌شوند) → `job_id` |
| GET | `/api/jobs/{id}` | وضعیت + نتیجه (ذخیره‌شده در `results/<id>.json`) |
| POST | `/api/generate` | playgroundِ تولیدِ greedy با سیاستِ `eviction`ِ واقعی |

مستندِ تعاملی: `http://172.16.22.61:8001/docs`

## 6. اجرا

```bash
cd /home/arahnema/sources/dr/futurekl && ./start_all.sh
# backend  : http://172.16.22.61:8001  (docs)
# frontend : http://172.16.22.61:3001  (SPA)
```

برای دسترسیِ فرانت به بک‌اند بدونِ CORS، پس از آن می‌توان یک Nitro proxy (`/api → 172.16.22.61:8001`) اضافه کرد.

## 7. اعدادِ نمونه (واقعی، gemma-3-4b-pt روی OpenBookQA row 276)

```
evict  per-step KL mean: [0.00, 0.31, 0.33, 0.08, 0.14, 0.15, 0.22, 0.06, 0.11, 0.05, 0.03, 0.04]
oracle_kept = [6, 13, 15, 17, 19, 28]        (frac=0.2، K=6)
NLL_ref = 1.379
policy      ΔNLL
oracle     +4.259   overlap 1.00
h2o        +3.474   overlap 0.33
position   +3.102   overlap 0.09
streaming  +0.644   overlap 0.09   (frac مؤثر بیشتر)
random     +5.110   overlap 0.09
```

### محدودیت‌ها

لازم است ذکر شود که در همین نمونهٔ کوچک، h2o به‌صورتِ تصادفی به `oracle` نزدیک‌تر از `position` است؛ روی نمونه‌های بلندتر (N بزرگ) شکاف معنا‌دارتر می‌شود؛ بودجه و افق m را در UI افزایش دهید.

## 8. مستنداتِ مرتبط

فرانت‌اند در `frontend/README.md` (قالبِ Nuxt Minimal Starter) توضیح داده شده است. اصطلاح‌ها در `GLOSSARY_FA.md` و خلاصهٔ غیرفنی در `خلاصه_ساده.md` آمده‌اند.
