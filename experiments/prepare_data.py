"""Make sure a suite file exists. If missing: build it with suite_store.build_suite (needs internet for the
real-question categories). A synthetic-only suite is refused (exit 1) unless FUTUREKL_ALLOW_SYNTHETIC=1,
because thesis results must rest on real questions; synthetic-only output is pipeline-test material."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

from . import common

ALLOW_ENV = "FUTUREKL_ALLOW_SYNTHETIC"


def main() -> int:
    if os.environ.get("FUTUREKL_FAKE") == "1":
        print("fake mode: data step skipped")
        return 0
    common.ensure_backend_path()
    from app import suite_store
    allow_synth = os.environ.get(ALLOW_ENV, "").lower() in {"1", "true", "yes"}
    path = suite_store.SUITE_PATH
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"suite file not found -> building {path}")
        try:
            suite_store.build_suite(n=90, lengths=[1000, 2000, 4000], include_real=True, out_path=path)
        except Exception as e:                                                       # noqa: BLE001
            if path.exists():
                path.unlink()                                                        # never leave a partial suite behind
            if not allow_synth:
                print(f"FAIL: could not build real categories ({type(e).__name__}: {e}).")
                print("Refusing to fall back to a synthetic-only suite. Set --allow-synthetic "
                      f"(or {ALLOW_ENV}=1) to override for pipeline tests only.")
                return 1
            print(f"WARN: could not build real categories ({type(e).__name__}: {e}); building SYNTHETIC-ONLY suite ({ALLOW_ENV}=1)")
            suite_store.build_suite(n=60, lengths=[1000, 2000, 4000], include_real=False, out_path=path)
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cnt = Counter(r.get("category", "?") for r in recs)
    print(f"suite: {path}  records={len(recs)}  categories={dict(cnt)}")
    if len(recs) < 20:
        print("FAIL: suite has fewer than 20 records")
        return 1
    if not any(c for c in cnt if not c.startswith("synth")):
        if not allow_synth:
            print(f"FAIL: suite has no real-question categories ({path}). "
                  f"Set --allow-synthetic (or {ALLOW_ENV}=1) to proceed with synthetic-only.")
            return 1
        print("WARN: suite has no real-question categories; results are synthetic only (weaker evidence)")
    print("NOTE: compare with proposal_eval/dataset_manifest*.json (sha256 per question) for an exact match with the thesis data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
