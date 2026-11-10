# Constitution — Future-KL Platform  (v1.0.0 · 2026-11-09)

> اصول تغییرناپذیر. هر spec/plan/task باید با این مواد سازگار باشد؛ `/speckit.analyze` تخطی را گزارش می‌کند.

## Article I — Library-First
هستهٔ علمی (`futurekl/domain`: oracle، metrics، selection، verdict) یک کتابخانهٔ مستقل است؛ **هیچ import از FastAPI/Nuxt/SQLite در آن ممنوع**. API فقط آن را صدا می‌زند.

## Article II — CLI Interface
هر قابلیت هسته از CLI در دسترس است: ورودی متن/JSON (stdin یا فایل)، خروجی JSON در stdout، خطا در stderr با کد خروج ≠ 0. (`python -m futurekl.cli oracle|sanity ...`)

## Article III — Test-First (NON-NEGOTIABLE)
ابتدا تست نوشته و **Red** تأیید می‌شود، سپس کد. ترتیب: contract → integration → e2e → unit. هیچ کدی بدون تست شکست‌خورده‌ٔ قبلی نوشته نمی‌شود.

## Article IV — Scientific Reproducibility (پروژه‌محور)
هر نتیجه با «اثر انگشت پیکربندی» ذخیره می‌شود: model_id، semantics، KL direction، SINK، m، m_eff، seed، حداکثر token، نسخهٔ کد، dtype. همان پیکربندی ⇒ همان نتیجه (در تلورانس عددی تعریف‌شده). seedها از پیش ثبت می‌شوند؛ حذف/جایگزینی نمونه پس از دیدن نتیجه ممنوع.

## Article V — Numerical & Resource Safety (پروژه‌محور)
(۱) تمام مسیرهای محاسبه زیر `torch.inference_mode`. (۲) مدل bf16، نمره‌ها float64. (۳) OOM ⇒ نصف‌کردن batch و تکرار؛ در batch=1 آیتم با دلیل رد می‌شود، کار نمی‌میرد. (۴) فقط یک کار GPU هم‌زمان. (۵) مقایسهٔ بین‌مدلی فقط با ورودی/توکن‌های یکسان.

## Article VI — Honest Reporting (پروژه‌محور)
(۱) حکم‌ها فقط با قاعدهٔ ثبت‌شدهٔ آماری صادر می‌شوند. (۲) هر نتیجه همراه n، سقف طول، و فهرست محدودیت‌های خودکار نمایش داده می‌شود. (۳) هیچ عددی ساخته/تنظیم نمی‌شود؛ شکست و «بی‌اثر» بودن عیناً گزارش می‌شود. (۴) ادعا فقط در دامنهٔ آزمون‌شده.

## Article VII — Simplicity
حداکثر ۲ پروژهٔ اجرایی (backend، frontend). بدون future-proofing؛ هر پیچیدگی اضافه در «Complexity Tracking» پلن توجیه شود.

## Article VIII — Anti-Abstraction
از torch/transformers/scipy/FastAPI/Nuxt UI مستقیم استفاده شود؛ یک نمایش واحد برای هر مدل داده.

## Article IX — Integration-First Testing
تست روی محیط واقعی: SQLite واقعی، مدل کوچک واقعی (GPT-2 با وزن تصادفی/tiny)، نمونهٔ سرویس واقعی. Mock فقط برای GPU/مدل بزرگ. قرارداد API پیش از پیاده‌سازی با contract test قفل می‌شود.

## Governance
اصلاح = مستندسازی دلیل + بازبینی + بررسی سازگاری عقب‌رو + افزودن ردیف تاریخ‌دار به این فایل. توجه: `specify init` مسیر `.specify/memory/constitution.md` می‌سازد؛ spec-driven.md به‌اختصار `memory/constitution.md` می‌نویسد.
