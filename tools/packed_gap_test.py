#!/usr/bin/env python
"""Does our installed transformers read a position-id gap as a packed-sequence
boundary?  Review round-11 (futurekl_fixed fork, FIXES.md F1) claims yes for
5.23.0; our official matrix ran on 5.20.2.  This script decides the matter on
OUR stack with OUR official judge model (gemma-3-4b-pt):

  ref      = fwd(S, contiguous positions)                       [reference]
  rm_gap   = fwd(S without token t, ORIGINAL positions, no mask)  <- our remove path
  rm_mask  = same + explicit all-ones attention_mask             <- fork's guard
  rm_reidx = fwd(S without token t, positions re-indexed 0..L-2)

If rm_gap != rm_mask, the guard changes the result on our version, i.e. the
packed-boundary inference is active here and every remove label ever produced
on this stack is suspect.  If they are bitwise equal, the fork's bug does not
exist in 5.20.2 and our numbers stand.
"""
import json
import sys

import torch

sys.path.insert(0, "backend")
from app import config, oracle  # noqa: E402


def main() -> int:
    # load exactly like backend/app/runner.py ModelStore.get (official path)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = config.DEFAULT_MODEL
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, config.DTYPE), attn_implementation="eager")
    model = model.to("cuda").eval()
    device = next(model.parameters()).device

    text = ("The mitochondria is the powerhouse of the cell. " * 30)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    N = ids.shape[1]
    t = N // 2  # remove one middle token, keeping original positions

    keep = torch.cat([ids[0, :t], ids[0, t + 1:]])[None]   # [1, N-1] with batch dim!
    pos_gap = torch.cat([torch.arange(t, device=device),
                         torch.arange(t + 1, N, device=device)])[None]
    pos_ref = torch.arange(N, device=device)[None]
    pos_reidx = torch.arange(N - 1, device=device)[None]
    ones = torch.ones_like(pos_gap)

    with torch.no_grad():
        print("fwd ref", flush=True)
        ref = oracle.fwd(model, input_ids=ids, position_ids=pos_ref,
                         **config.USE_CACHE_KW).logits.float()
        torch.cuda.synchronize()
        print("fwd gap", flush=True)
        gap = oracle.fwd(model, input_ids=keep, position_ids=pos_gap,
                         **config.USE_CACHE_KW).logits.float()
        torch.cuda.synchronize()
        print("fwd mask", flush=True)
        mask = oracle.fwd(model, input_ids=keep, position_ids=pos_gap,
                          attention_mask=ones, **config.USE_CACHE_KW).logits.float()
        torch.cuda.synchronize()
        print("fwd reidx", flush=True)
        reidx = oracle.fwd(model, input_ids=keep, position_ids=pos_reidx,
                           **config.USE_CACHE_KW).logits.float()
        torch.cuda.synchronize()
        print("fwd done", flush=True)

    from transformers.masking_utils import find_packed_sequence_indices
    pm = find_packed_sequence_indices(pos_gap)
    pm_none = find_packed_sequence_indices(pos_ref)

    def md(a, b):
        k = min(a.shape[1], b.shape[1])
        d = (a[0, :k] - b[0, :k]).abs()
        return float(d.max()), float(d.mean())

    d_gap_mask, m_gap_mask = md(gap, mask)
    d_ref_gap, _ = md(ref[:, 1:], gap)     # damage seen by the (unchanged) judge
    d_ref_mask, _ = md(ref[:, 1:], mask)   # damage seen by the guarded judge
    d_ref_reidx, _ = md(ref[:, 1:], reidx)
    gap_identical_reidx = bool(torch.allclose(gap, reidx, atol=1e-5))

    out = {
        "transformers": __import__("transformers").__version__,
        "model": name,
        "N": int(N), "removed_t": int(t),
        "packed_indices_gap_not_none": pm is not None,
        "packed_indices_contiguous_none": pm_none is None,
        "gap_vs_mask_max": d_gap_mask, "gap_vs_mask_mean": m_gap_mask,
        "kl_damage_unchanged_path": d_ref_gap,
        "kl_damage_guarded_path": d_ref_mask,
        "kl_damage_reindexed": d_ref_reidx,
        "gap_bitwise_equals_reindexed": gap_identical_reidx,
        "bug_active_on_this_stack": d_gap_mask > 1e-4,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
