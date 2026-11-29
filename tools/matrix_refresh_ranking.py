"""Build the final three-model method ranking from the refreshed matrix.

Reads results/matrix_refresh_compare.json (produced by matrix_refresh_compare.py)
and writes results/matrix_refresh_ranking.json: one row per scored method with
the refreshed per-model rho_bar (rounded to 3 dp, exactly as printed in the
thesis table), the mean over the models where the method is scored, and the
rank ordered by that mean. Deterministic; no GPU, no new measurement.

    python3 tools/matrix_refresh_ranking.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("FUTUREKL_RANK_SRC") or ROOT / "results" / "matrix_refresh_compare.json")
OUT = Path(os.environ.get("FUTUREKL_RANK_OUT") or ROOT / "results" / "matrix_refresh_ranking.json")

MODELS = ["gemma-3-4b-pt", "Qwen2.5-3B-Instruct", "Hermes-3-Llama-3.1-8B"]


def main() -> int:
    cmp_data = json.loads(SRC.read_text(encoding="utf-8"))["models"]
    methods = sorted({m for k in MODELS for m in cmp_data[k]["per_method"]})
    rows = []
    for meth in methods:
        rho = {}
        vals = []
        for mk in MODELS:
            pm = cmp_data[mk]["per_method"].get(meth)
            if pm is None or pm.get("rho_new") is None:
                rho[mk] = None
            else:
                v = round(pm["rho_new"], 3)
                rho[mk] = v
                vals.append(v)
        mean = round(sum(vals) / len(vals), 3) if vals else None
        rows.append({"method": meth, "rho": rho, "n_models": len(vals), "mean": mean})
    rows.sort(key=lambda r: (-(r["mean"] if r["mean"] is not None else -9.0), r["method"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    out = {
        "source": "results/matrix_refresh_compare.json",
        "models": MODELS,
        "note": "rho_bar of refreshed (parity-fixed) matrix vs remove judge; "
                "rounded to 3 dp; mean over models where scored; rank by mean.",
        "n_rows": len(rows),
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} methods)")
    for r in rows:
        cells = " ".join(f"{r['rho'][m]:+.3f}" if r["rho"][m] is not None else "  n/a" for m in MODELS)
        mean = f"{r['mean']:+.3f}" if r["mean"] is not None else "n/a"
        print(f"{r['rank']:2d} {r['method']:22s} {cells}  mean {mean}  ({r['n_models']}m)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
