"""Generic in-process async job manager (one GPU worker at a time, all kinds)."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Callable, Dict, List

import json

from . import config


class JobManager:
    def __init__(self, max_workers: int = 1):
        self._jobs: Dict[str, dict] = {}
        self._lock = threading.Lock()
        for _ in range(max_workers):
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            job = None
            with self._lock:
                for j in self._jobs.values():
                    if j["status"] == "queued":
                        job = j
                        job["status"] = "running"
                        break
            if job is None:
                time.sleep(0.5)
                continue
            try:
                job["progress"] = 0.15
                job["result"] = job["fn"](job["params"])
                job["status"] = "done"
                job["progress"] = 1.0
            except Exception as e:
                job["status"] = "error"
                job["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}"
            finally:
                job["finished"] = time.time()
                self._save(job)

    def _save(self, job: dict):
        try:
            path = config.RESULTS_DIR / f"{job['id']}.json"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({k: v for k, v in job.items() if k != "fn"},
                          fh, ensure_ascii=False, default=str)
        except Exception:
            pass

    def submit(self, kind: str, params: dict, fn: Callable) -> dict:
        job = {"id": uuid.uuid4().hex[:12], "kind": kind, "params": params, "fn": fn,
               "status": "queued", "progress": 0.0, "error": None,
               "result": {}, "created": time.time(), "finished": None}
        with self._lock:
            self._jobs[job["id"]] = job
        self._save(job)
        return job

    def get(self, job_id: str) -> Dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
        if j is not None:
            return {k: v for k, v in j.items() if k != "fn"}
        return None

    def list(self, limit: int = 50) -> List[dict]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j["created"], reverse=True)[:int(limit)]
            return [{k: v for k, v in j.items() if k != "fn"} for j in items]

    def load_saved(self, job_id: str):
        p = config.RESULTS_DIR / f"{job_id}.json"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        return None


manager = JobManager()
