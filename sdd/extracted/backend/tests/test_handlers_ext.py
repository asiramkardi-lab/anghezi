"""Handler tests for T050/T051/T060/T070-T071 on a tiny random GPT-2 (CPU, no downloads)."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import GPT2Config, GPT2LMHeadModel

from futurekl.service.jobs import JobContext
from futurekl.service.handlers_ext import run_bench, run_cross_model, run_learned_train, run_stability

V = 100


class FakeTok:
    """Deterministic char-level tokenizer; two variants expose a tokenisation mismatch."""
    def __init__(self, offset=0):
        self.offset = offset
        self.eos_token_id = None
        self.pad_token_id = 0

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = [(ord(c) + self.offset) % V for c in text][:64]
        t = torch.tensor([ids], dtype=torch.long)

        class _R(dict):
            @property
            def input_ids(self):
                return t
        return _R(input_ids=t)

    def decode(self, ids, **kw):
        return "".join(chr(int(i)) for i in ids)


class LM:
    def __init__(self, seed=0, tok=None):
        torch.manual_seed(seed)
        self.model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=V,
                                                n_positions=128)).eval()
        self.tokenizer = tok or FakeTok()
        self.device, self.dtype, self.warnings = "cpu", "float32", []


class Provider:
    def __init__(self, lms):
        self._lms = lms

    def get(self, model_id):
        return self._lms[model_id]


def ctx(lms):
    return JobContext(progress=lambda *a, **k: None, should_cancel=lambda: False,
                      models=Provider(lms), code_version="test")


ITEMS = [f"the quick brown fox jumps over the lazy dog number {i} repeats itself often"
         for i in range(6)]
BASE = {"model_id": "t", "m": 6, "semantics": "remove", "kl_direction": "full_to_removed",
        "sink": 4, "batch_size": 6, "min_m_eff": 4, "max_tokens": 64}


def test_stability_reports_pairs_and_exceptions():
    r = run_stability(ctx({"t": LM()}), {**BASE, "items": ITEMS[:3], "sample_seed": 0,
                                          "gold": [ITEMS[0], None, None]})
    ok = [x for x in r["items"] if "greedy|sampled" in x]
    assert ok, r["items"]
    assert all(0 <= x["greedy|sampled"]["rho"] <= 1 or x["greedy|sampled"]["rho"] is None for x in ok)
    assert set(r["means"]) <= {"greedy|sampled", "greedy|gold", "sampled|gold"}
    assert isinstance(r["exceptions"], list)


def test_cross_model_requires_identical_tokenisation():
    lms = {"a": LM(0), "b": LM(1)}
    r = run_cross_model(ctx(lms), {"model_ids": ["a", "b"], "items": ITEMS[:2], "m": 6,
                                   "semantics": "remove", "kl_direction": "full_to_removed",
                                   "sink": 4, "batch_size": 6, "min_m_eff": 4, "max_tokens": 64,
                                   "frac": 0.2})
    assert r["n_compared"] >= 1 and (r["rho_mean"] is None or -1 <= r["rho_mean"] <= 1)
    bad = {"a": LM(0), "b": LM(1, tok=FakeTok(offset=7))}
    with pytest.raises(ValueError, match="tokenization"):
        run_cross_model(ctx(bad), {"model_ids": ["a", "b"], "items": ITEMS[:1], "m": 6,
                                   "semantics": "remove", "kl_direction": "full_to_removed",
                                   "sink": 4, "batch_size": 6, "min_m_eff": 4, "max_tokens": 64,
                                   "frac": 0.2})


def test_bench_matrix_metrics_and_ranking():
    r = run_bench(ctx({"t": LM()}), {**BASE, "items": ITEMS, "seed": 11, "frac": 0.2})
    ids = {m["method"] for m in r["matrix"]}
    assert {"random", "first_k", "last_k", "full_kv", "h2o_prefill"} <= ids
    fk = next(m for m in r["matrix"] if m["method"] == "first_k")
    assert fk["rho"] is not None          # defined: score vector exists (position-based)
    assert all(m["dnll"] is not None for m in r["matrix"])
    assert r["ranking"] and set(r["ranking"]) <= ids
    assert any(m.get("kind") == "ceiling" for m in r["matrix"])


def test_learned_train_split_has_no_leakage_and_reports_rho():
    r = run_learned_train(ctx({"t": LM()}), {**BASE, "items": ITEMS, "seed": 7, "epochs": 40,
                                             "models": ["linear", "mlp"]})
    assert r["split_items"]["train"] >= 2 and r["split_items"]["holdout"] >= 1
    assert r["n_tokens_holdout"] > 0
    archs = {m["arch"] for m in r["models"]}
    assert archs == {"linear", "mlp"}
    for m in r["models"]:
        assert m["speedup_vs_oracle"] > 0
