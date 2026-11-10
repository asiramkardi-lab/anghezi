"""Contract/integration tests with REAL SQLite and a fake (instant) handler registry."""
import time
import pytest
pytest.importorskip("fastapi"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from futurekl.api.app import create_app
from futurekl.config import Settings
from futurekl.domain.errors import Cancelled

OK = {"model_id": "tiny", "prompt": "hello world again and again"}

def make(tmp_path, handlers, **kw):
    return TestClient(create_app(Settings(db_path=str(tmp_path / "t.db"), **kw), handlers=handlers, models=object()))

def wait(c, jid, want, t=5):
    end = time.time() + t
    while time.time() < end:
        j = c.get(f"/api/v1/jobs/{jid}").json()
        if j["status"] in want: return j
        time.sleep(0.02)
    raise AssertionError(j)

def test_submit_poll_and_idempotency(tmp_path):
    with make(tmp_path, {"oracle": lambda ctx, p: {"echo": p["prompt"]}}) as c:
        r = c.post("/api/v1/jobs", json={"kind": "oracle", "params": OK})
        assert r.status_code == 202 and r.json()["reused"] is False
        j = wait(c, r.json()["id"], {"succeeded"}); assert j["result"] == {"echo": OK["prompt"]}
        r2 = c.post("/api/v1/jobs", json={"kind": "oracle", "params": OK}); assert r2.json()["id"] == j["id"] and r2.json()["reused"]
        r3 = c.post("/api/v1/jobs", json={"kind": "oracle", "params": OK, "force": True}); assert r3.json()["id"] != j["id"]

@pytest.mark.parametrize("params", [{**OK, "m": 0}, {**OK, "prompt": "   "}, {"model_id": "x"}])
def test_422_on_bad_params(tmp_path, params):
    with make(tmp_path, {"oracle": lambda c, p: {}}) as c:
        assert c.post("/api/v1/jobs", json={"kind": "oracle", "params": params}).status_code == 422

def test_sanity_param_bounds(tmp_path):
    with make(tmp_path, {"verify.sanity": lambda c, p: {}}) as c:
        base = {"model_id": "x", "items": ["a"] * 5}
        for bad in ({**base, "items": ["a"] * 3}, {**base, "frac": 0.6}, {**base, "items": ["a"] * 4 + [" "]}):
            assert c.post("/api/v1/jobs", json={"kind": "verify.sanity", "params": bad}).status_code == 422
        assert c.post("/api/v1/jobs", json={"kind": "verify.sanity", "params": base}).status_code == 202

def test_unknown_and_unimplemented(tmp_path):
    with make(tmp_path, {"oracle": lambda c, p: {}}) as c:
        assert c.post("/api/v1/jobs", json={"kind": "nope", "params": {}}).status_code == 422
        assert c.post("/api/v1/jobs", json={"kind": "bench", "params": {}}).status_code == 501
        ks = {k["kind"]: k["implemented"] for k in c.get("/api/v1/kinds").json()}
        assert ks["oracle"] and not ks["bench"]

def test_failure_is_recorded_and_worker_survives(tmp_path):
    def boom(ctx, p):
        if p["prompt"].startswith("boom"): raise RuntimeError("x")
        return {"ok": 1}
    with make(tmp_path, {"oracle": boom}) as c:
        a = c.post("/api/v1/jobs", json={"kind": "oracle", "params": {**OK, "prompt": "boom!"}}).json()
        assert wait(c, a["id"], {"failed"})["error"].startswith("RuntimeError")
        b = c.post("/api/v1/jobs", json={"kind": "oracle", "params": OK}).json()
        wait(c, b["id"], {"succeeded"})

def test_cancel_running_and_queued_and_finished(tmp_path):
    def slow(ctx, p):
        for _ in range(200):
            if ctx.should_cancel(): raise Cancelled()
            time.sleep(0.02)
        return {}
    with make(tmp_path, {"oracle": slow}) as c:
        a = c.post("/api/v1/jobs", json={"kind": "oracle", "params": {**OK, "prompt": "a a a a"}}).json()
        b = c.post("/api/v1/jobs", json={"kind": "oracle", "params": {**OK, "prompt": "b b b b"}}).json()
        wait(c, a["id"], {"running"})
        assert c.delete(f"/api/v1/jobs/{b['id']}").status_code == 202           # queued -> cancelled
        assert c.delete(f"/api/v1/jobs/{a['id']}").status_code == 202           # running -> cooperative
        wait(c, a["id"], {"cancelled"}); assert wait(c, b["id"], {"cancelled"})
        assert c.delete(f"/api/v1/jobs/{a['id']}").status_code == 409
        assert c.delete("/api/v1/jobs/nope").status_code == 404

def test_queue_full_429(tmp_path):
    with make(tmp_path, {"oracle": lambda c, p: time.sleep(0.3) or {}}, max_queue=1) as c:
        assert c.post("/api/v1/jobs", json={"kind": "oracle", "params": {**OK, "prompt": "q1 q1"}}).status_code == 202
        assert c.post("/api/v1/jobs", json={"kind": "oracle", "params": {**OK, "prompt": "q2 q2"}}).status_code == 429

def test_sse_status_progress_done(tmp_path):
    def h(ctx, p):
        ctx.progress(1, 2, "half"); ctx.progress(2, 2, "full"); return {"ok": 1}
    with make(tmp_path, {"oracle": h}) as c:
        j = c.post("/api/v1/jobs", json={"kind": "oracle", "params": OK}).json()
        wait(c, j["id"], {"succeeded"})
        text = c.get(f"/api/v1/jobs/{j['id']}/events").text          # terminal job: snapshot + done
        assert "event: status" in text and "event: done" in text
        assert c.get("/api/v1/jobs/nope/events").status_code == 404

def test_restart_marks_running_interrupted(tmp_path):
    from futurekl.service.store import JobStore
    s = JobStore(str(tmp_path / "t.db")); j = s.create("oracle", {}, "h"); s.update(j["id"], status="running")
    s2 = JobStore(str(tmp_path / "t.db")); assert s2.recover() == [] and s2.get(j["id"])["status"] == "interrupted"

def test_health(tmp_path):
    with make(tmp_path, {}) as c:
        assert c.get("/api/v1/health").json()["status"] == "ok"
