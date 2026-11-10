"""Integration tests on a REAL tiny GPT-2 with random weights (Article IX). Needs torch+transformers."""
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import GPT2Config, GPT2LMHeadModel
from futurekl.domain.oracle import OracleConfig, compute_importance, mean_nll
from futurekl.domain.errors import Cancelled

V = 100

@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=V, n_positions=64)).eval()

@pytest.fixture
def data():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, V, (14,), generator=g), torch.randint(0, V, (6,), generator=g)

def brute(model, P, Y, i, direction="full_to_removed"):
    """Independent reference: full logits, explicit positions, no logits_to_keep, no batching."""
    ids = torch.cat([P, Y[:-1]]); L = len(ids); m = len(Y)
    with torch.no_grad():
        lf = torch.log_softmax(model(ids[None], position_ids=torch.arange(L)[None]).logits[0, -m:].double(), -1)
        keep = [j for j in range(L) if j != i]
        lr = torch.log_softmax(model(ids[keep][None], position_ids=torch.tensor(keep)[None]).logits[0, -m:].double(), -1)
    p, q = (lf.exp(), lr) if direction == "full_to_removed" else (lr.exp(), lf)
    a, b = (lf, lr) if direction == "full_to_removed" else (lr, lf)
    return (p * (a - b)).sum(-1).clamp_min(0).sum().item()

@pytest.mark.parametrize("direction", ["full_to_removed", "removed_to_full"])
def test_matches_bruteforce(model, data, direction):            # SC-001
    P, Y = data
    r = compute_importance(model, P, Y, OracleConfig(batch_size=5, kl_direction=direction))
    for i in range(4, len(P)):
        assert r.importance[i].item() == pytest.approx(brute(model, P, Y, i, direction), rel=1e-4, abs=1e-6)

def test_sink_is_nan_and_scores_nonnegative(model, data):
    P, Y = data
    r = compute_importance(model, P, Y)
    assert torch.isnan(r.importance[:4]).all() and (r.importance[4:] >= 0).all()
    assert r.m_eff == len(Y) and r.per_step.shape == (len(P), len(Y))

def test_batch_size_invariance_and_determinism(model, data):    # SC-002
    P, Y = data
    a = compute_importance(model, P, Y, OracleConfig(batch_size=1)).importance
    b = compute_importance(model, P, Y, OracleConfig(batch_size=7)).importance
    c = compute_importance(model, P, Y, OracleConfig(batch_size=7)).importance
    nan_free = lambda t: torch.nan_to_num(t, nan=-1.0)
    assert torch.allclose(a[4:], b[4:], rtol=1e-4, atol=1e-6) and torch.equal(nan_free(b), nan_free(c))

def test_positions_preserved_on_remove(model, data):
    P, Y = data; seen = []
    h = model.register_forward_pre_hook(lambda mod, a, kw: seen.append(kw.get("position_ids")), with_kwargs=True)
    try: compute_importance(model, P, Y, OracleConfig(batch_size=1))
    finally: h.remove()
    L = len(P) + len(Y) - 1
    removed = seen[1]                                  # first removal (i=sink=4)
    assert removed.shape[-1] == L - 1 and 4 not in removed[0].tolist() and removed[0, -1].item() == L - 1

def test_input_validation(model, data):
    P, Y = data
    with pytest.raises(ValueError): compute_importance(model, P[:4], Y)               # N <= sink
    with pytest.raises(ValueError): compute_importance(model, P, Y[:2])               # m_eff < min

def test_cancel_between_batches(model, data):
    P, Y = data
    with pytest.raises(Cancelled): compute_importance(model, P, Y, should_cancel=lambda: True)

def test_oom_backoff(model, data, monkeypatch):
    import futurekl.domain.oracle as o
    real = o._chunk_logprobs
    def flaky(m, P_, Y_, sets, sem, cache=None):
        if len(sets) > 2: raise torch.cuda.OutOfMemoryError("sim")
        return real(m, P_, Y_, sets, sem, cache)
    monkeypatch.setattr(o, "_chunk_logprobs", flaky)
    P, Y = data
    r = compute_importance(model, P, Y, OracleConfig(batch_size=8))
    assert r.final_batch_size <= 2 and torch.isfinite(r.importance[4:]).all()

@pytest.mark.parametrize("sem", ["mask", "zero"])
def test_other_semantics_finite(model, data, sem):
    P, Y = data
    r = compute_importance(model, P, Y, OracleConfig(semantics=sem, batch_size=4))
    assert torch.isfinite(r.importance[4:]).all() and (r.importance[4:] >= 0).all()

def test_group_nll_baseline_and_effect(model, data):
    P, Y = data
    base = mean_nll(model, P, Y, [], "remove")
    assert base > 0 and mean_nll(model, P, Y, [6, 7], "remove") != pytest.approx(base)
