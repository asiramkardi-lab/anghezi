"""Compare the clean-room method harness with the old thesis kv_bridge on Gemma3-270M.

On Gemma3 the old hook captured real post-RoPE Q/K (kq_source="real"), so the
old harness is a valid reference.  This check confirms that the clean-room
per-layer context builder (scratch captures -> LayerContext) gives the same
policy decisions and token scores as the old implementation; only the damage
metric differs by design (old: attention-mask eviction, new: remove-only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/home/arahnema/sources/dr/futurekl/backend")

from fk.methods import all_method_names, capture_layers, run_methods_on_layers  # noqa: E402
from fk.models_scratch import load_model, resolve_model_dir  # noqa: E402
from fk.parity_test import DEV  # noqa: E402


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-3-270m"
    Nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    model, _ = load_model(repo, dtype=torch.bfloat16)
    model.to(DEV).eval()
    model_dir = str(resolve_model_dir(repo))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    text = ("The capital of Australia is Canberra and the largest city is Sydney. "
            "The museum closes early on Mondays. " * 12)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)[:, :Nmax]
    N = ids.shape[1]
    frac = 0.2
    layers = capture_layers(model, ids)
    res_new = run_methods_on_layers(layers, N, frac=frac)

    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                              attn_implementation="eager")
    hf.to(DEV).eval()
    from app import kv_bridge
    block = kv_bridge.score_kv_methods(hf, ids, torch.zeros((1, 4), dtype=torch.long, device=DEV),
                                       4, 4, all_method_names(), N, frac,
                                       sink_tokens=4, observation_window=32)
    print(f"repo={repo} N={N} frac={frac} old kq_source={block.get('kq_source')}")
    print(f"{'method':16s} {'score_rho':>9s} {'keep_jacc':>9s} {'old_kept':>8s} {'new_kept':>8s}")
    from scipy.stats import spearmanr
    rhos = []
    for row in block["methods"]:
        nm = row["method"]
        new = res_new[nm]
        old_imp = np.asarray(row["imp"], dtype=np.float64)
        old_keep = np.asarray(row["kept"], dtype=bool)
        rho = None
        if old_imp.std() > 0 and new["imp"].std() > 0:
            r = spearmanr(old_imp, new["imp"]).statistic
            rho = float(r) if np.isfinite(r) else None
            rhos.append(rho)
        j = (old_keep & new["keep"]).sum() / max(1, (old_keep | new["keep"]).sum())
        print(f"{nm:16s} {str(None if rho is None else round(rho,4)):>9s} "
              f"{j:9.4f} {int(old_keep.sum()):8d} {int(new['keep'].sum()):8d}")
    print(f"mean score rho={np.mean(rhos):.4f} n={len(rhos)}")


if __name__ == "__main__":
    main()
