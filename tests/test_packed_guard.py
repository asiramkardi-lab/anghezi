"""CPU unit test for the packed-sequence guard in oracle.fwd (review round-11).

transformers >= ~4.5x reads a JUMP in position_ids as the start of a new packed
sequence when no attention_mask is passed (masking_utils.find_packed_sequence_indices).
run_remove keeps original positions, so a removed unit creates exactly such a jump.
The guard switches the inference off with an explicit all-ones mask.  On our GPU
stack (transformers 5.20.2, gemma-3-4b-pt) the guarded and unguarded gap forwards
differ by max |Δlogit| = 17.8 — see tools/packed_gap_test.py and
results/remove_guard_effect.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import oracle  # noqa: E402


def _tiny_model():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=99, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True)
    return LlamaForCausalLM._from_config(cfg, dtype=torch.float32).eval()


def _gap_and_positions(N: int, t: int):
    ids = torch.arange(1, N + 1)[None] % 97 + 1
    keep = torch.cat([ids[0, :t], ids[0, t + 1:]])[None]
    pos_gap = torch.cat([torch.arange(t), torch.arange(t + 1, N)])[None]
    return ids, keep, pos_gap


def test_guarded_gap_equals_explicit_all_ones_mask():
    model = _tiny_model()
    N, t = 40, 17
    ids, keep, pos_gap = _gap_and_positions(N, t)
    ones = torch.ones_like(pos_gap)
    with torch.no_grad():
        guarded = oracle.fwd(model, input_ids=keep, position_ids=pos_gap).logits
        explicit = oracle.fwd(model, input_ids=keep, position_ids=pos_gap,
                              attention_mask=ones).logits
    assert torch.allclose(guarded, explicit, atol=1e-5)
    assert guarded.shape == explicit.shape


def test_guard_is_noop_for_contiguous_positions():
    model = _tiny_model()
    N = 40
    ids = (torch.arange(1, N + 1)[None] % 97) + 1
    pos = torch.arange(N)[None]
    with torch.no_grad():
        a = oracle.fwd(model, input_ids=ids, position_ids=pos).logits
        b = oracle.fwd(model, input_ids=ids, position_ids=pos,
                       attention_mask=torch.ones_like(pos)).logits
        c = oracle.fwd(model, input_ids=ids).logits          # no position_ids at all
    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(a, c, atol=1e-6)


def test_position_jump_is_detected_as_packed_by_transformers():
    """Documents the upstream behaviour the guard defends against (skips if the
    helper moves or disappears in a future transformers)."""
    pytest.importorskip("transformers")
    try:
        from transformers.masking_utils import find_packed_sequence_indices
    except ImportError:
        pytest.skip("installed transformers has no packed-sequence inference")
    _, _, pos_gap = _gap_and_positions(40, 17)
    packed = find_packed_sequence_indices(pos_gap)
    assert packed is not None and int(packed.max()) >= 1     # jump -> 2 segments
    contiguous = find_packed_sequence_indices(torch.arange(40)[None])
    assert contiguous is None                                 # no jump -> no split
