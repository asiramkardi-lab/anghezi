"""Cross-check the clean-room removal oracle against the old HF implementation.

Only the physical-removal intervention (`remove_gap`, the thesis definition) is
evaluated.  Two things are measured:

  1. clean-room scratch `remove_gap` vs old `futurekl.backend.app.oracle.run_remove`
     on the same checkpoint with identical ids / continuation / horizon;
  2. `remove_gap` (original RoPE positions, gap at the deleted slot) vs
     `remove_compact` (positions re-indexed contiguously) on the same prompt:
     how much does the position policy change the importance ranking?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/arahnema/sources/dr/futurekl/backend")

from fk.models_scratch import load_model, resolve_model_dir  # noqa: E402
from fk.oracle import eos_ids_from_hf, generate_ref, oracle_importance  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
    scratch, cfg = load_model(repo, dtype=torch.bfloat16)
    scratch.to(DEV).eval()
    model_dir = str(resolve_model_dir(repo))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                              attn_implementation="eager")
    hf.to(DEV).eval()

    text = "The capital of Australia is Canberra, and the largest city is Sydney."
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)[:, :14]
    N = ids.shape[1]
    m = 6
    y, m_eff = generate_ref(scratch, ids, m, eos_ids_from_hf(model_dir, tok))
    print(f"repo={repo} N={N} m={m} m_eff={m_eff} y={y.tolist()}", flush=True)

    from app import oracle as old_oracle
    units = old_oracle.make_units(N)[1]
    old_diffs, _ = old_oracle.run_remove(
        hf, ids, y, units, m, m_eff, batch_tokens=10**9, max_batch=1)
    new = oracle_importance(scratch, ids, y, m_eff, mode="remove_gap", batch_units=1)
    print("old diffs shape", old_diffs.shape, "new", new.diffs.shape, flush=True)
    d = np.abs(old_diffs.astype(np.float64) - new.diffs.astype(np.float64))
    print(f"remove_gap: old-HF vs new-scratch  max|diff|={d.max():.3e}  mean={d.mean():.3e}", flush=True)
    print(f"  imp spearman={spearman(old_diffs.sum(1), new.imp):.6f}", flush=True)
    print("  old imp[:4]", np.round(old_diffs.sum(1)[:4], 4), flush=True)
    print("  new imp[:4]", np.round(new.imp[:4], 4), flush=True)

    # position policy: gap vs compact (same removal, different RoPE positions)
    rc = oracle_importance(scratch, ids, y, m_eff, mode="remove_compact", batch_units=1)
    print(f"gap vs compact: imp spearman={spearman(new.imp, rc.imp):.4f} "
          f"max|d|={np.abs(new.imp - rc.imp).max():.3f} "
          f"sum ratio={rc.imp.sum() / new.imp.sum():.3f}", flush=True)
    print("CROSSCHECK DONE", flush=True)


if __name__ == "__main__":
    main()
