# Quickstart (اعتبارسنجی سناریوها)
1. `cd backend && pip install -e .[dev] && pytest -q` ⇒ همه سبز.
2. `uvicorn futurekl.api.app:app --port 8001`
3. `curl localhost:8001/api/v1/health`
4. oracle: POST /api/v1/jobs {kind:"oracle",params:{model_id:"sshleifer/tiny-gpt2",prompt:"The capital of France is Paris. The capital of Italy is",m:8}} ⇒ 202 ⇒ GET /jobs/{id} ⇒ succeeded، `tokens[0..3].is_sink=true`.
5. sanity: ≥۵ آیتم ⇒ verdict و limitations.
6. `cd frontend && npm i && npm run dev` ⇒ http://localhost:3000 ⇒ صفحهٔ «اعتبارسنجی» ⇒ نتیجه با توضیح فارسی.
7. سناریوی لغو: ارسال کار طولانی ⇒ DELETE ⇒ status=cancelled در ≤ یک batch.
8. سناریوی ری‌استارت: کشتن سرور حین running ⇒ بعد از بالا آمدن status=interrupted.
