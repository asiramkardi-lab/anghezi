"""Tiny end-to-end check of the model plumbing (one short prompt): remove / evict / zero / swap must return
finite, non-negative (m_eff-masked) divergences of the right shape."""
from __future__ import annotations

import os
import sys

import numpy as np

from . import collect, common


def main() -> int:
    if os.environ.get("FUTUREKL_FAKE") == "1":
        print("fake mode: smoke skipped")
        return 0
    common.ensure_backend_path()
    from app.oracle import make_units, run_evict, run_remove, run_swap, run_zero
    model_id = os.environ.get("FUTUREKL_MODEL") or "google/gemma-3-4b-pt"
    item = collect.select_prompts(1, 1)[0]
    model, tok = collect.load_model(model_id)
    p = collect.prepare(model, tok, item, 96, 8, os.environ.get("FUTUREKL_TRUNCATE_SIDE", "right"))
    units = make_units(p["N"], 0)[1][:12]
    bt, bb = collect.batch_cfg()
    ok = True
    for nm, fn in (("remove", run_remove), ("evict", run_evict), ("zero", run_zero)):
        d, _ = fn(model, p["ids"], p["y"], units, p["m"], p["m_eff"], bt, bb, "kl")
        d = np.asarray(d)
        good = d.shape == (len(units), p["m"]) and np.isfinite(d).all() and (d >= -1e-6).all()
        print(f"{nm:7s} shape={d.shape} finite={np.isfinite(d).all()} min={d.min():.2e} max={d.max():.2e} -> {'OK' if good else 'BAD'}")
        ok &= bool(good)
    s, _ = run_swap(model, p["ids"], p["y"], units, p["m"], p["m_eff"], bt, bb, "kl", [5, 6, 7])
    s = np.asarray(s)
    good = s.shape == (len(units), p["m"]) and np.isfinite(s).all() and (s >= -1e-6).all()
    print(f"swap    shape={s.shape} min={s.min():.2e} max={s.max():.2e} -> {'OK' if good else 'BAD'}")
    ok &= bool(good)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
