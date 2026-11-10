# Implementation Plan: Future-KL Platform
**Spec**: ./spec.md · **Constitution**: ../../.specify/memory/constitution.md

## Summary
هستهٔ کتابخانه‌ای (oracle/metrics/verdict) + سرویس FastAPI با صف کار تک‌GPU + SPA مبتنی بر Nuxt 4. همه‌چیز محلی (SQLite).

## Technical Context
Python 3.12 · FastAPI · pydantic v2 · torch ≥2.4 · transformers ≥4.50 · scipy · numpy · SQLite (stdlib) · uvicorn
Frontend: Nuxt 4 (SPA، `ssr:false`) · @nuxt/ui (Tailwind 4) · TypeScript · EventSource
Testing: pytest + httpx (+ tiny GPT-2 واقعی)، vitest برای composableها، Playwright اختیاری
Target: یک ماشین با ۱–۲ GPU (۲۴GB) · Scale: ده‌ها job/روز، N تا ~۹۵۰۰ token

## Constitution Check (Phase −1 Gates)
- [x] I Library-first: `futurekl/domain` بدون وابستگی وب
- [x] II CLI: `futurekl/cli.py`
- [x] III Test-first: tasks.md ابتدا تست‌ها
- [x] IV Reproducibility: `ConfigFingerprint` در هر نتیجه
- [x] V Safety: inference_mode، OOM backoff، صف تک‌GPU
- [x] VI Honest reporting: `limitations` خودکار در handlerها
- [x] VII Simplicity: ۲ پروژه (backend, frontend)، بدون Redis/Celery/Postgres
- [x] VIII Anti-abstraction: فریمورک‌ها مستقیم
- [x] IX Integration-first: SQLite و GPT-2 tiny واقعی

## Project Structure
```
backend/
  futurekl/domain/{oracle,metrics,selection,verdict}.py   # Article I
  futurekl/service/{models,store,jobs,handlers}.py
  futurekl/api/{app,schemas}.py
  futurekl/cli.py
  tests/{contract,integration,unit}
frontend/app/{pages,components,composables,assets}
specs/001-futurekl-platform/...
```

## Key Design Decisions (جزئیات در research.md)
1. حذف تک‌token ⇒ همهٔ ورودی‌های batch هم‌طول ⇒ بدون padding و بدون attention-mask.
2. `logits_to_keep=m` تا از ساخت logits کل (N×V) جلوگیری شود (vocab گمّا ≈262k).
3. KL در float32 روی m×V، جمع روی مراحل float64.
4. batch تطبیقی با OOM-backoff؛ نتیجه مستقل از batch.
5. صف FIFO تک‌worker؛ اجرای محاسبه در thread؛ پیشرفت از طریق SSE با fallback polling.
6. نتایج در SQLite (JSON)؛ ایدمپوتنسی با hash پیکربندی.
7. بهینه‌سازی اختیاری (فاز آخر): بازاستفادهٔ KV پیشوند [0,i) برای حذف i؛ فقط در صورت برابری عددی با مسیر پایه.

## Phases
P0 قرارداد و تست‌های contract · P1 هستهٔ دامنه (US1,US2) · P2 سرویس/صف/API · P3 UI · P4 پایداری+بین‌مدلی (US3) · P5 ماتریس ۲۵ روش (US4) · P6 جانشین (US5) · P7 بهینه‌سازی و مستندسازی.

## Complexity Tracking
| انحراف | دلیل | جایگزین ساده‌تر ردشده |
|---|---|---|
| thread worker + asyncio | GPU کار blocking است | multiprocessing (پیچیده‌تر، بارگذاری دوبارهٔ مدل) |
| SSE | رویداد یک‌طرفه کافی | WebSocket (غیرضروری) |
