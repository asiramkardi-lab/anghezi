#!/usr/bin/env python3
"""Aggregate battery3 + resume3 results into summary3.json (+ stdout digest).

Inputs : logs/api/{F3,A3,G3,B3,C3,E3}_*.json, logs/manifest3.json,
         raw/stability_it_full/, raw/cross_model_full/ (D-lane)
Output : proposal_eval/summary3.json  — everything the Persian report needs.
Run after the battery completes; safe to re-run.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = HERE / "logs" / "api"
RAW = HERE / "raw"


def load(tag: str) -> dict | None:
    p = API / f"{tag}.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    if j.get("status") != "done":
        return {"_error": str(j.get("error", ""))[:200]}
    return j.get("result") or {}


def sanity_row(res: dict) -> dict:
    out = {"model": res.get("model_id"), "category": res.get("category"),
           "verdict": res.get("verdict"), "n_items": len(res.get("rows", []))}
    for side in ("top", "random", "bottom"):
        d = res.get(side) or {}
        out[side] = {k: d.get(k) for k in ("mean", "median", "n_worse")}
    pr = res.get("pairs") or {}
    out["pairs"] = {k: {kk: v.get(kk) for kk in
                        ("mean_diff", "wins", "n", "wilcoxon_p_greater")}
                    for k, v in pr.items()}
    pc = res.get("per_category") or {}
    out["per_category"] = pc
    return out


def bench_rows(res: dict) -> list[dict]:
    rows = res.get("methods") or []
    return [{"method": r.get("method"), "source": r.get("source"),
             "spearman": r.get("spearman"), "kendall": r.get("kendall"),
             "recall_at_k": r.get("recall_at_k"),
             "delta_nll_mean": r.get("delta_nll_mean"),
             "jaccard_oracle": r.get("jaccard_oracle"), "n": r.get("n")}
            for r in rows]


def main() -> None:
    summary: dict = {"generated_from": sorted(p.name for p in API.glob("*.json"))}

    # ---- sanity lanes (F wide + A deep)
    sanity: dict[str, dict] = {}
    for p in sorted(API.glob("*.json")):
        tag = p.stem
        if not (tag.startswith("F3_") or tag.startswith("A3_")):
            continue
        res = load(tag)
        sanity[tag] = sanity_row(res) if res and "_error" not in res else res
    summary["sanity"] = sanity

    # ---- paper-bench lanes (G wide + B deep)
    bench: dict[str, dict] = {}
    for p in sorted(API.glob("*.json")):
        tag = p.stem
        if not (tag.startswith("G3_pbw_") or tag.startswith("B3_pb_")):
            continue
        res = load(tag)
        if res and "_error" not in res:
            bench[tag] = {"model": res.get("model_id"), "n_items_ok": res.get("n_items_ok"),
                          "seed": res.get("seed"), "runtime_s": res.get("runtime_s"),
                          "methods": bench_rows(res)}
        else:
            bench[tag] = res
    summary["paper_bench"] = bench

    # ---- mismatch (C3), flow (E3_flow), insights (E3_insights): keep full result
    for key, pat in (("mismatch", "C3_mismatch"), ("flow", "E3_flow"),
                     ("insights", "E3_insights")):
        got = {}
        for p in sorted(API.glob(f"{pat}*.json")):
            got[p.stem] = load(p.stem)
        summary[key] = got

    # ---- D-lane raw dirs
    for key, d in (("stability", RAW / "stability_it_full"),
                   ("cross_model", RAW / "cross_model_full")):
        summary[key] = {"exists": d.exists(),
                        "files": sorted(x.name for x in d.iterdir()) if d.exists() else []}

    out = HERE / "summary3.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- stdout digest
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    for tag, row in sanity.items():
        if row and "_error" not in row:
            print(f"SANITY {tag:28s} verdict={row['verdict']:6s} n={row['n_items']:2d} "
                  f"top={row['top']['mean']} rand={row['random']['mean']} "
                  f"bot={row['bottom']['mean']}")
        else:
            print(f"SANITY {tag:28s} MISSING/ERROR {row}")
    for tag, b in bench.items():
        if b and "_error" not in b:
            top = sorted((m for m in b["methods"] if m["spearman"] is not None),
                         key=lambda m: -m["spearman"])[:3]
            print(f"BENCH  {tag:30s} n={b['n_items_ok']} best=" +
                  ", ".join(f"{m['method']}({m['spearman']})" for m in top))
        else:
            print(f"BENCH  {tag:30s} MISSING/ERROR {b}")


if __name__ == "__main__":
    main()
