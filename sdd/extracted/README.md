# Future-KL — SDD + Backend + Frontend

## ساختار
- `futurekl-sdd/` : بستهٔ spec-kit (constitution، spec، plan، research، data-model، contracts، quickstart، tasks، checklist). آن را در ریشهٔ ریپو کپی کنید و با `specify init --here` و دستورهای `/speckit.*` ادامه دهید.
- `backend/` : FastAPI + هستهٔ oracle.  `pip install -e .[dev] && pytest -q`  سپس  `uvicorn futurekl.api.app:create_app --factory --port 8001`
- `frontend/` : Nuxt 4.  `npm i && npm run dev`  (آدرس API: `NUXT_PUBLIC_API_BASE`)

## وضعیت صادقانه
- اجرا و تأیید شده: ۱۱ تست واحد دامنه (metrics/selection/verdict) ✔
- نوشته‌شده ولی اجرا نشده (محیط من torch/fastapi/pytest/node ندارد): تست‌های oracle (GPT-2 tiny)، تست‌های API، کل فرانت. اول `pytest -q` را اجرا کنید.
- پیاده‌سازی‌شده: oracle (remove/mask/zero)، ΔNLL گروهی، sanity + حکم، صف job، SSE، CLI، UI.
- هنوز نیست (در tasks.md با شناسه): stability، cross-model، ماتریس ۲۵ روش، جانشین آموختنی، بهینه‌سازی KV-prefix. API برای آن‌ها ۵۰۱ می‌دهد.
