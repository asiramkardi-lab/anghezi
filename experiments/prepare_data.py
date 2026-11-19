"""Make sure a suite file exists. If missing: build it with suite_store.build_suite (needs internet for the
real-question categories; falls back to synthetic-only with a loud warning)."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

from . import common


def main() -> int:
    if os.environ.get("FUTUREKL_FAKE") == "1":
        print("fake mode: data step skipped")
        return 0
    common.ensure_backend_path()
    from app import suite_store
    path = suite_store.SUITE_PATH
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"suite file not found -> building {path}")
        try:
            suite_store.build_suite(n=90, lengths=[1000, 2000, 4000], include_real=True, out_path=path)
        except Exception as e:                                                       # noqa: BLE001
            print(f"WARN: could not build real categories ({type(e).__name__}: {e}); building SYNTHETIC-ONLY suite")
            suite_store.build_suite(n=60, lengths=[1000, 2000, 4000], include_real=False, out_path=path)
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cnt = Counter(r.get("category", "?") for r in recs)
    print(f"suite: {path}  records={len(recs)}  categories={dict(cnt)}")
    if len(recs) < 20:
        print("FAIL: suite has fewer than 20 records")
        return 1
    if not any(c for c in cnt if not c.startswith("synth")):
        print("WARN: suite has no real-question categories; results mix of synthetic only (weaker evidence)")
    print("NOTE: compare with proposal_eval/dataset_manifest*.json (sha256 per question) for an exact match with the thesis data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
