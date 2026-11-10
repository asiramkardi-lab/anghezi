"""SQLite job store (stdlib). One connection, guarded by a lock (writes come from worker thread + event loop)."""
from __future__ import annotations
import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Optional

TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}
_COLS = ("id", "kind", "params", "config_hash", "status", "done", "total", "message",
         "result", "error", "created_at", "started_at", "finished_at")


class JobStore:
    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, kind TEXT, params TEXT, config_hash TEXT, status TEXT,
                done INTEGER DEFAULT 0, total INTEGER DEFAULT 0, message TEXT DEFAULT '',
                result TEXT, error TEXT, created_at REAL, started_at REAL, finished_at REAL)""")
            self._db.execute("CREATE INDEX IF NOT EXISTS ix_hash ON jobs(config_hash, status)")
            self._db.commit()

    @staticmethod
    def _row(r: sqlite3.Row, with_result: bool) -> dict[str, Any]:
        d = dict(r)
        d["params"] = json.loads(d["params"]) if d["params"] else {}
        d["result"] = json.loads(d["result"]) if (with_result and d["result"]) else None
        if not with_result:
            d["has_result"] = r["result"] is not None
        return d

    def create(self, kind: str, params: dict, config_hash: str) -> dict:
        jid = uuid.uuid4().hex
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs(id,kind,params,config_hash,status,created_at) VALUES(?,?,?,?,?,?)",
                (jid, kind, json.dumps(params, ensure_ascii=False), config_hash, "queued", time.time()))
            self._db.commit()
        return self.get(jid)

    def get(self, jid: str, with_result: bool = True) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return self._row(r, with_result) if r else None

    def list(self, status: Optional[str] = None, limit: int = 50) -> list[dict]:
        q, args = "SELECT * FROM jobs", []
        if status:
            q += " WHERE status=?"; args.append(status)
        q += " ORDER BY created_at DESC LIMIT ?"; args.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        return [self._row(r, False) for r in rows]

    def update(self, jid: str, **fields) -> None:
        if "result" in fields and fields["result"] is not None:
            fields["result"] = json.dumps(fields["result"], ensure_ascii=False, allow_nan=False)
        assert set(fields) <= set(_COLS)
        sets = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), jid))
            self._db.commit()

    def find_reusable(self, config_hash: str) -> Optional[dict]:
        """Same config already succeeded or is still pending => reuse (idempotency)."""
        with self._lock:
            r = self._db.execute(
                "SELECT * FROM jobs WHERE config_hash=? AND status IN ('queued','running','succeeded') "
                "ORDER BY created_at DESC LIMIT 1", (config_hash,)).fetchone()
        return self._row(r, True) if r else None

    def recover(self) -> list[str]:
        """After restart: running => interrupted; return queued ids (oldest first)."""
        with self._lock:
            self._db.execute("UPDATE jobs SET status='interrupted', finished_at=?, "
                             "error='server restarted while running' WHERE status='running'", (time.time(),))
            self._db.commit()
            rows = self._db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at").fetchall()
        return [r["id"] for r in rows]

    def count_pending(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
