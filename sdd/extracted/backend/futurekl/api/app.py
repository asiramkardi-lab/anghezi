from __future__ import annotations
import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from ..config import Settings
from ..service.handlers_registry import HANDLERS
from ..service.jobs import JobManager, QueueFull
from ..service.models import ModelProvider
from ..service.store import JobStore, TERMINAL
from .schemas import ALL_KINDS, PARAM_MODELS, JobCreate


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, handlers: dict | None = None, models=None) -> FastAPI:
    settings = settings or Settings()
    store = JobStore(settings.db_path)
    mgr = JobManager(store, handlers if handlers is not None else HANDLERS,
                     models or ModelProvider(settings.dtype), settings.max_queue, settings.code_version)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await mgr.start()
        yield
        await mgr.stop()

    app = FastAPI(title="Future-KL API", version=settings.code_version, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/v1/health")
    def health():
        info = {"status": "ok", "pending_jobs": store.count_pending(), "cuda": False, "gpus": []}
        try:
            import torch
            info["cuda"] = torch.cuda.is_available()
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        except ImportError:
            pass
        return info

    @app.get("/api/v1/kinds")
    def kinds():
        return [{"kind": k, "implemented": k in mgr.handlers, "task": t} for k, t in ALL_KINDS.items()]

    @app.post("/api/v1/jobs", status_code=202)
    def create_job(body: JobCreate):
        if body.kind not in ALL_KINDS:
            raise HTTPException(422, f"نوع کار نامعتبر: {body.kind}")
        if body.kind not in mgr.handlers:
            raise HTTPException(501, f"هنوز پیاده‌سازی نشده (task {ALL_KINDS[body.kind]} در tasks.md)")
        model = PARAM_MODELS.get(body.kind)
        try:
            params = model(**body.params).model_dump() if model else body.params
        except ValidationError as e:
            raise HTTPException(422, json.loads(e.json(include_url=False))) from e
        try:
            job, created = mgr.submit(body.kind, params, body.force)
        except QueueFull:
            raise HTTPException(429, "صف پر است؛ کمی بعد دوباره تلاش کنید.")
        return {**job, "reused": not created}

    @app.get("/api/v1/jobs")
    def list_jobs(status: str | None = None, limit: int = 50):
        return store.list(status, limit)

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str):
        job = store.get(job_id)
        if not job:
            raise HTTPException(404, "کار پیدا نشد")
        return job

    @app.delete("/api/v1/jobs/{job_id}", status_code=202)
    def cancel_job(job_id: str):
        r = mgr.cancel(job_id)
        if r == "missing":
            raise HTTPException(404, "کار پیدا نشد")
        if r == "finished":
            raise HTTPException(409, "کار پایان یافته است")
        return {"status": "cancelling"}

    @app.get("/api/v1/jobs/{job_id}/events")
    async def events(job_id: str):
        q = mgr.subscribe(job_id)            # subscribe BEFORE snapshot: no lost 'done'
        job = store.get(job_id, with_result=False)
        if not job:
            mgr.unsubscribe(job_id, q)
            raise HTTPException(404, "کار پیدا نشد")

        async def gen():
            try:
                yield _sse("status", job)
                if job["status"] in TERMINAL:
                    yield _sse("done", job)
                    return
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    yield _sse(ev["event"], ev["data"])
                    if ev["event"] == "done":
                        return
            finally:
                mgr.unsubscribe(job_id, q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


# run with:  uvicorn futurekl.api.app:create_app --factory --port 8001
