"""Parity checks: scratch models vs HuggingFace transformers (same checkpoints)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fk.models_scratch import load_model, resolve_model_dir  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def hf_reference(repo_id: str, dtype=torch.bfloat16, attn_implementation="eager"):
    from transformers import AutoModelForCausalLM

    path = resolve_model_dir(repo_id)
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, attn_implementation=attn_implementation
    )
    model.eval()
    return model


def test_logits(repo_id: str, dtype=torch.bfloat16, seq_len: int = 47):
    print(f"\n=== parity logits: {repo_id} ===", flush=True)
    model, cfg = load_model(repo_id, dtype=dtype)
    model.to(DEV)
    hf = hf_reference(repo_id, dtype=dtype).to(DEV)

    torch.manual_seed(0)
    ids = torch.randint(0, cfg["vocab_size"], (1, seq_len), device=DEV)
    with torch.no_grad():
        out = model(ids, return_hidden=True)
        lg = out["logits"].float()
        hlg = hf(ids).logits.float()
    diff = (lg - hlg).abs()
    print("  n_layers:", cfg["n_layers"], "max|diff|:", empty_or(diff.max().item()),
          "mean|diff|:", empty_or(diff.mean().item()), flush=True)
    print("  argmax equal:", int((lg.argmax(-1) == hlg.argmax(-1)).float().mean().item() * 100), "%", flush=True)
    return diff.max().item()


def empty_or(x):
    return x


def test_positions(repo_id: str, dtype=torch.bfloat16):
    print(f"\n=== position_ids parity: {repo_id} ===", flush=True)
    model, cfg = load_model(repo_id, dtype=dtype)
    model.to(DEV)
    hf = hf_reference(repo_id, dtype=dtype).to(DEV)
    torch.manual_seed(1)
    ids = torch.randint(0, cfg["vocab_size"], (1, 30), device=DEV)
    pos = torch.cat([torch.arange(0, 10), torch.arange(11, 31)])[None].to(DEV)  # gap at 10
    with torch.no_grad():
        lg = model(ids, position_ids=pos)["logits"].float()
        hlg = hf(ids, position_ids=pos).logits.float()
    diff = (lg - hlg).abs().max().item()
    print("  gap-position max|diff|:", diff, flush=True)
    return diff


def test_cache_generate(repo_id: str, dtype=torch.bfloat16, n_gen: int = 12):
    print(f"\n=== cache generation parity: {repo_id} ===", flush=True)
    model, cfg = load_model(repo_id, dtype=dtype)
    model.to(DEV)
    torch.manual_seed(2)
    ids = torch.randint(0, cfg["vocab_size"], (1, 25), device=DEV)
    with torch.no_grad():
        y_scratch = model.greedy_generate(ids, n_gen)
        # full non-cached greedy reference using the scratch model itself
        seq = ids.clone()
        y_full = []
        for _ in range(n_gen):
            lg = model(seq)["logits"][:, -1, :]
            nxt = src_argmax(lg)
            y_full.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        y_full = torch.cat(y_full, dim=1)
    eq = bool(torch.equal(y_scratch, y_full))
    print("  cache==nocache tokens:", eq, "seq:", y_scratch[0].tolist()[:8], flush=True)
    return eq


def src_argmax(lg):
    return torch.argmax(lg, dim=-1, keepdim=True)


def main():
    models = sys.argv[1:] or ["Qwen/Qwen3-0.6B", "google/gemma-3-270m"]
    for m in models:
        test_logits(m)
        test_positions(m)
        test_cache_generate(m)
    print("\nALL PARITY CHECKS DONE", flush=True)


if __name__ == "__main__":
    main()
