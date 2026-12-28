"""Add the oracle-keep damage baseline to completed per-item result files.

For each item the oracle keep set (SINK + top budget- SINK tokens by canonical
remove_gap importance) is evaluated with the same remove-only damage used for
the 25 KV policies.  This gives the reference row "oracle_keep" at the same
compression rate (kept = round(frac*N)) as every method.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fk.experiments import (SINK, SUITE_PATH, k_budget, load_suite, oracle_kept,
                            tokenize_item)
from fk.methods import eval_keep_sets_remove
from fk.models_scratch import load_model, resolve_model_dir
from fk.oracle import reference_rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-items", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, _ = load_model(args.model)
    model.to(args.device).eval()
    model_dir = resolve_model_dir(args.model)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    items = {int(it.get("idx", 0)): it for it in load_suite(args.n_items, args.seed)}

    item_dir = Path(args.out_dir) / "items"
    for p in sorted(item_dir.glob("item_*.json")):
        rec = json.loads(p.read_text())
        if "error" in rec or "oracle_keep_damage" in rec:
            continue
        it = items.get(int(rec["idx"]))
        if it is None:
            continue
        ids = tokenize_item(tok, it, args.device, args.max_tokens)
        N = ids.shape[1]
        if N != rec["N"]:
            print(f"skip {p.name}: N mismatch {N} vs {rec['N']}")
            continue
        m = rec["m"]
        y = torch.zeros((1, m), dtype=torch.long, device=args.device)
        yv = rec["y"]
        y[0, : len(yv)] = torch.tensor(yv, dtype=torch.long, device=args.device)
        p_ref, _ = reference_rows(model, ids, y, rec["m_eff"])
        imp = np.asarray(rec["imp"], dtype=np.float64)
        keep = oracle_kept(imp, N, args.frac)
        ev = eval_keep_sets_remove(model, ids, y, p_ref, rec["m_eff"], [keep])
        rec["oracle_keep_damage"] = {
            "kept": int(keep.sum()), "budget": int(k_budget(N, args.frac)),
            "delta_nll_remove": round(float(ev["delta_nll_remove"][0]), 5),
            "kl_remove_mean": round(float(ev["kl_remove_mean"][0]), 5),
        }
        p.write_text(json.dumps(rec, ensure_ascii=False))
        print(f"{p.name}: N={N} dNLL={rec['oracle_keep_damage']['delta_nll_remove']} "
              f"KL={rec['oracle_keep_damage']['kl_remove_mean']}")


if __name__ == "__main__":
    main()
