"""FIFO single-worker job manager: persistent, cancellable, with live events (SSE)."""
from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from ..domain.errors import Cancelled
from .store import JobStore, TERMINAL

log = logging.getLogger("futurekl.jobs")


@dataclass
class JobContext:
    progress: Callable[..., None]
    should_cancel: Callable[[], bool]
    models: Any
    code_version: str = "0"


class QueueFull(Exception): ...


def config_hash(kind: str, params: dict) -> str:
    return hashlib.sha256(json.dumps([kind, params], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:32]


class JobManager:
    def __init__(self, store: JobStore, handlers: dict[str, Callable], models: Any,
                 max_queue: int = 20, code_version: str = "0"):
        self.store, self.handlers, self.models = store, handlers, models
        self.max_queue, self.code_version = max_queue, code_version
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._cancel: set[str] = set()
        self._subs: dict[str, list[asyncio.Queue]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        for jid in self.store.recover():
            self._queue.put_nowait(jid)
        self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    # ---- API used by routes -------------------------------------------------
    def submit(self, kind: str, params: dict, force: bool = False) -> tuple[dict, bool]:
        h = config_hash(kind, params)
        if not force and (old := self.store.find_reusable(h)):
            return old, False
        if self.store.count_pending() >= self.max_queue:
            raise QueueFull()
        job = self.store.create(kind, params, h)
        self._queue.put_nowait(job["id"])
        return job, True

    def cancel(self, jid: str) -> str:
        job = self.store.get(jid, with_result=False)
        if not job:
            return "missing"
        if job["status"] in TERMINAL:
            return "finished"
        if job["status"] == "queued":
            self.store.update(jid, status="cancelled", finished_at=time.time())
            self._publish(jid, "done", self.store.get(jid, False))
        else:
            self._cancel.add(jid)  # cooperative: honoured at next batch boundary
        return "ok"

    def subscribe(self, jid: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.setdefault(jid, []).append(q)
        return q

    def unsubscribe(self, jid: str, q: asyncio.Queue) -> None:
        if q in self._subs.get(jid, []):
            self._subs[jid].remove(q)

    # ---- internals ----------------------------------------------------------
    def _publish(self, jid: str, event: str, data: dict) -> None:
        for q in list(self._subs.get(jid, [])):
            q.put_nowait({"event": event, "data": data})

    def _progress_from_thread(self, jid: str, done: int, total: int, message: str = "") -> None:
        self.store.update(jid, done=done, total=total, message=message)
        if self._loop:
            self._loop.call_soon_threadsafe(
                self._publish, jid, "progress", {"done": done, "total": total, "message": message})

    def _run(self, job: dict) -> dict:
        ctx = JobContext(
            progress=lambda d, t, msg="": self._progress_from_thread(job["id"], d, t, msg),
            should_cancel=lambda: job["id"] in self._cancel, models=self.models,
            code_version=self.code_version)
        return self.handlers[job["kind"]](ctx, job["params"])

    async def _worker(self) -> None:
        while True:
            jid = await self._queue.get()
            job = self.store.get(jid)
            if not job or job["status"] != "queued":
                continue
            self.store.update(jid, status="running", started_at=time.time())
            self._publish(jid, "status", self.store.get(jid, False))
            try:
                result = await asyncio.to_thread(self._run, job)
                self.store.update(jid, status="succeeded", result=result, finished_at=time.time())
            except Cancelled:
                self.store.update(jid, status="cancelled", finished_at=time.time())
            except NotImplementedError as e:
                self.store.update(jid, status="failed", error=f"پیاده‌سازی نشده: {e}", finished_at=time.time())
            except Exception as e:  # noqa: BLE001 - job must never kill the worker
                log.exception("job %s failed", jid)
                self.store.update(jid, status="failed", error=f"{type(e).__name__}: {str(e)[:500]}",
                                  finished_at=time.time())
            finally:
                self._cancel.discard(jid)
                self._publish(jid, "done", self.store.get(jid, False))
