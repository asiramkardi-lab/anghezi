#!/usr/bin/env python
"""Round-11: compare the pre-guard official X runs with the guarded rerun.

For every step (x1 x2 x6 x9 div) this reads
  OLD : results/experiments_full_20261120/<step>/result.json   (buggy fwd, 20 Nov)
  NEW : results/experiments_guarded_20261129/<step>/result.json (guarded fwd)
flattens the numeric leaves of `result`, and writes one row per shared key with
old/new values so the thesis rewrite can cite old->new pairs directly.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results" / "experiments_full_20261120"
NEW = ROOT / "results" / "experiments_guarded_20261129"
STEPS = ["x1", "x2", "x6", "x9", "div"]


def flat(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        nums = [x for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if nums:
            out[prefix + ".__mean"] = sum(nums) / len(nums)
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float, bool, str)) and prefix:
        out[prefix] = obj
    return out


def main() -> int:
    report = {"old": str(OLD.relative_to(ROOT)), "new": str(NEW.relative_to(ROOT)), "steps": {}}
    for step in STEPS:
        po, pn = OLD / step / "result.json", NEW / step / "result.json"
        if not pn.exists():
            report["steps"][step] = {"status": "new run missing"}
            continue
        rn = json.loads(pn.read_text(encoding="utf-8"))["result"]
        entry = {"new_verdict": rn.get("verdict"), "new_n_errors": rn.get("n_errors")}
        if po.exists():
            ro = json.loads(po.read_text(encoding="utf-8"))["result"]
            entry["old_verdict"] = ro.get("verdict")
            fo, fn = flat(ro), flat(rn)
            pairs = []
            for k in sorted(set(fo) & set(fn)):
                ov, nv = fo[k], fn[k]
                if isinstance(ov, (int, float)) and isinstance(nv, (int, float)) \
                        and not isinstance(ov, bool):
                    if ov != nv:
                        pairs.append({"key": k, "old": round(ov, 4), "new": round(nv, 4)})
                elif ov != nv:
                    pairs.append({"key": k, "old": ov, "new": nv})
            entry["changed"] = pairs
        else:
            entry["old_verdict"] = None
        report["steps"][step] = entry
    dst = ROOT / "results" / "xtests_guard_compare.json"
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for s, e in report["steps"].items():
        print(s, e.get("old_verdict"), "->", e.get("new_verdict"),
              f"({len(e.get('changed', []))} changed keys)")
    print(f"wrote {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
