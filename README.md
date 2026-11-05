# Future-KL Lab — نسخهٔ واقعی

جایگزین واقعیِ اپلیکیشن دموی `myTest` (که فقط اعداد شبیه‌سازی‌شده می‌داد).

**گزارش‌ها:** شرحِ کاملِ ایده و تحلیل آن در `IDEA_REPORT.md` · عدد و جدولِ بنچ‌ماتریس و اعتبارسنجی‌ها در `RESULTS_REPORT.md` · جمع‌بندیِ ارزیابی روی مدل‌های مختلفِ دستوری (it) در `VERIFY_IT_MODELS_REPORT.md` · تکرارِ دقیقِ آزمون‌هایِ اصلیِ newSunnet با پرامپتِ کامل (۳۸/۳۸ سبز روی هر سه خانواده) در `VERIFY_ORIGINAL_TESTS_REPORT.md` · گردآوریِ نتایجِ همهٔ آزمایش‌ها در یک نگاه در `EXPERIMENTS_REPORT.md`.

**واژه‌نامة فارسی:** آنچه در متون و رابط کاربری «**مجموعهٔ دادهٔ آزمون**» خوانده می‌شود، همان Benchmark Suite است. نام‌های کاربری نیز یکدست شدند: فایل `data/test_set.jsonl`، صفحهٔ `/test-set` و مسیرهای `/api/test-set*`. نام‌های کهنه (`suite.jsonl`، `/api/suite*`) به‌عنوان سازگاریِ بازگشتی همچنان کار می‌کنند.

**معماری:** بک‌اند Python **FastAPI** + فرانت **Nuxt 4** (SPA)، روی gp01 در `/home/arahnema/sources/dr/futurekl/`.

## چرا «واقعی» است

| موضوع | در myTest (دمو) | در اینجا |
|---|---|---|
| مدل | فقط ابرداده / پروفایل هاردکد | **لود واقعی وزن‌ها** از HF (cache-first) + forward واقعی GPU |
| دیتاست | نمونه‌های دست‌نویس در کد | ردیف‌های **واقعی** از HF datasets (cache-first) |
| Future-KL | فرمول بسته با ثابت‌های دستی (`0.0028 + …`) | **leave-one-out واقعی**: هر توکن حذف/ماسک می‌شود و KL بین توزیع مرجع و مداخله، ردیف‌به‌ردیف از logits واقعی سنجیده می‌شود |
| ΔNLL سیاست‌ها | همبستگی‌های ساخته‌شده | **بازمحاسبهٔ واقعی:** فقط توکن‌های حفظ‌شده‌ی سیاست در توجه می‌مانند و NLL ادامه روی logits واقعی گرفته می‌شود |
| latency | `Math.random()*8` | زمان واقعی توسط `time` |
| Gemini | نصب ولی استفاده‌نشده | حذف شده (بی‌ربط) |

## معماری اجرا

- **کش HF:** اولویت با `/mnt/cephfs/.cache/huggingface` (اگر mount باشد) سپس `~/.cache/huggingface`. با `FUTUREKL_HF_CACHE` قابل بازنویسی است.
- **GPU:** پیش‌فرض `cuda:0` (انتخاب شما؛ با `FUTUREKL_GPU=1` برای یک اجرا بازنویسی می‌شود).
- **مدل پیش‌فرض:** `google/gemma-3-4b-pt`. سریع‌تر: `google/gemma-3-1b-pt`.
- **سرویس‌ها:** بک‌اند `:8001`، فرانت dev `:3001`.

## API

| روش | مسیر | توضیح |
|---|---|---|
| GET | `/api/status` | دستگاه، مسیر کش، نتایج |
| GET | `/api/models` | مدل‌ها (کش + metadata واقعی) |
| GET | `/api/datasets` | دیتاست‌ها (REAL) |
| GET | `/api/datasets/preview?dataset=..&split=..` | ردیف‌های واقعی (کش/سرور HF) |
| POST | `/api/oracle/run` | اجرای async اوراکل → `job_id` |
| GET | `/api/jobs/{id}` | وضعیت + نتیجه (ذخیره‌شده در `results/<id>.json`) |
| POST | `/api/generate` | پلی‌گراند تولید greedy با سیاست eviction واقعی |

مستند تعاملی: `http://172.16.22.61:8001/docs`

## اجرا

```bash
cd /home/arahnema/sources/dr/futurekl && ./start_all.sh
# backend  : http://172.16.22.61:8001  (docs)
# frontend : http://172.16.22.61:3001  (SPA)
```

برای دسترسی فرانت به بک‌اند بدون CORS می‌توان بعداً یک Nitro proxy (`/api → 172.16.22.61:8001`) اضافه کرد.

## اعداد نمونه (واقعی، gemma-3-4b-pt روی OpenBookQA row 276)

```
evict  per-step KL mean: [0.00, 0.31, 0.33, 0.08, 0.14, 0.15, 0.22, 0.06, 0.11, 0.05, 0.03, 0.04]
oracle_kept = [6, 13, 15, 17, 19, 28]        (فراك=0.2، K=6)
NLL_ref = 1.379
policy      ΔNLL
oracle     +4.259   overlap 1.00
h2o        +3.474   overlap 0.33
position   +3.102   overlap 0.09
streaming  +0.644   overlap 0.09   (فـrac مؤثر بیشتر)
random     +5.110   overlap 0.09
```
توجه: در همین نمونهٔ کوچک، h2o تصادفاً به معیار مرجع بهینه نزدیک‌تر از «موقعیت» است؛ روی نمونه‌های بلندتر (N بزرگ) شکاف معنا دارتر می‌شود — بودجه و افق m را در UI زیاد کنید.
