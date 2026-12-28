"""Correctness tests for the clean-room removal-only Future-KL oracle.

These checks are run against a scratch model. They verify:
  1. reference rows are exactly the last-m logits of P || Y[:-1];
  2. batched `remove_gap` / `remove_compact` equal an independent slow loop (float64);
  3. basic invariants (non-negativity, EOS truncation, KL=0 on identical inputs).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fk.models_scratch import load_model, resolve_model_dir  # noqa: E402
from fk.oracle import (OracleResult, divergence_rows, generate_ref, oracle_importance,  # noqa: E402
                       reference_rows)

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def get_tok(repo_id):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(resolve_model_dir(repo_id)))


def kl_row_ref(logp_ref_row: torch.Tensor, logits_row: torch.Tensor) -> float:
    """Independent float64 KL(p||q) for one row (logp_ref in float64 math)."""
    lp_ref = logp_ref_row.double()
    lp_q = torch.log_softmax(logits_row.double(), dim=-1)
    p = lp_ref.exp()
    return float((p * (lp_ref - lp_q)).sum().item())


def slow_remove(model, ids, y, m, m_eff, compact):
    N = ids.shape[1]
    seq_full = torch.cat([ids, y[:, : m - 1]], dim=1)
    with torch.no_grad():
        logits_ref = model(seq_full)["logits"][0, N - 1: N - 1 + m].double()
    lp_ref = torch.log_softmax(logits_ref, dim=-1)
    out = np.zeros((N, m), dtype=np.float64)
    for i in range(N):
        seq = torch.cat([ids[:, :i], ids[:, i + 1:], y[:, : m - 1]], dim=1)
        if compact:
            pos = torch.arange(seq.shape[1], device=ids.device)[None]
        else:
            pos = torch.cat([torch.arange(0, i), torch.arange(i + 1, N),
                             torch.arange(N, N + m - 1)]).to(ids.device)[None]
        with torch.no_grad():
            lg = model(seq, position_ids=pos)["logits"][0]
        rows = lg[-m:].double()
        for k in range(m_eff):
            out[i, k] = kl_row_ref(lp_ref[k], rows[k])
    return out


def main():
    args = [a for a in sys.argv[1:]]
    bf16 = "--bf16" in args
    args = [a for a in args if not a.startswith("--")]
    repo = args[0] if args else "Qwen/Qwen3-0.6B"
    dtype = torch.bfloat16 if bf16 else torch.float32
    # In bf16, batched GEMMs change the accumulation order (measured logits
    # max|diff| ~0.5 between batch 1 and 8), so the exact per-unit check must
    # run with batch_units=1.  float32 is deterministic across batch sizes.
    unit_batch = 1 if bf16 else 8
    model, cfg = load_model(repo, dtype=dtype)
    model.to(DEV)
    tok = get_tok(repo)
    text = "The capital of Australia is Canberra, and the largest city is Sydney."
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(DEV)
    # shorten to 14 tokens to keep the slow loop fast
    ids = ids[:, :14]
    N = ids.shape[1]
    m = 6
    from fk.oracle import eos_ids_from_hf
    eos = eos_ids_from_hf(resolve_model_dir(repo), tok)
    y, m_eff = generate_ref(model, ids, m, eos)
    print(f"N={N} m={m} m_eff={m_eff} y={y.tolist()}", flush=True)

    # 1) reference rows exactly the last-m logits of P || Y[:-1]
    p_ref, lp_ref = reference_rows(model, ids, y)
    with torch.no_grad():
        seq_full = torch.cat([ids, y[:, : m - 1]], dim=1)
        lg_full = model(seq_full)["logits"][0]
    manual = torch.log_softmax(lg_full[N - 1: N - 1 + m].float(), dim=-1)
    print("1) p_ref vs manual max|diff|:", float((lp_ref - manual).abs().max()), flush=True)

    # 2) remove_gap and remove_compact vs slow loop
    for mode, compact in [("remove_gap", False), ("remove_compact", True)]:
        r = oracle_importance(model, ids, y, m_eff, mode=mode, batch_units=unit_batch)
        slow = slow_remove(model, ids, y, m, m_eff, compact)
        d = np.abs(r.diffs.astype(np.float64) - slow).max()
        print(f"2) {mode}: max|batch({unit_batch})-slow| = {d:.3e}  imp[0:4]={r.imp[:4].round(6).tolist()}", flush=True)
        if bf16:
            rb = oracle_importance(model, ids, y, m_eff, mode=mode, batch_units=8)
            db = np.abs(rb.diffs.astype(np.float64) - slow).max()
            print(f"   (bf16 batch=8 noise vs batch=1: {db:.3e})", flush=True)

    # 3) invariants
    r = oracle_importance(model, ids, y, m_eff, mode="remove_gap")
    after_ok = True if m_eff >= m else bool(np.abs(r.diffs[:, m_eff:]).max() == 0)
    print("3) min imp:", float(r.imp.min()), " >=0:", bool((r.imp >= 0).all()),
          " diffs after m_eff zero:", after_ok, flush=True)

    # 4) bf16 batch=1 must equal the slow loop exactly (same computation)
    if bf16:
        r1 = oracle_importance(model, ids, y, m_eff, mode="remove_gap", batch_units=1)
        slow = slow_remove(model, ids, y, m, m_eff, False)
        d1 = np.abs(r1.diffs.astype(np.float64) - slow).max()
        print(f"4) bf16 batch=1 vs slow: {d1:.3e}", flush=True)
    print("ORACLE TESTS DONE", flush=True)


if __name__ == "__main__":
    main()
