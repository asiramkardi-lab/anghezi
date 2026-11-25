"""Data-pipeline guard for the needle-drop bug class (err.md round 6, section 4.1).

Two runs of this project were invalidated because a gold/needle token fell outside
the input window after chat-template tokenization + left truncation (X3 at cap
1024, and the first task-accuracy run at cap 384).  These tests reproduce the
canonical prompt construction of ``backend/app/paper_bench.py`` (chat template,
``add_special_tokens=False``, keep the LAST ``cap`` tokens) and assert the gold
answer is present in the window for every item the suite builders promised to
place inside it.  They run in the ``tests`` step of ``run_all.sh``, i.e. before
any GPU step, and require only the cached Gemma tokenizer (CPU).

Also guards the ``add_special_tokens`` unification: every prompt-text tokenization
in ``backend/app`` must use ``add_special_tokens=False`` because the chat template
already carries the model's special tokens.
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

CAP_TASK = 384          # cap used by the task-accuracy probe (section 6.14)
CAP_X3 = 1024           # smallest X3 cap (band 44 fix)
# Categories whose needles were deliberately placed inside the window by
# tools/build_task_suite.py / tools/build_suite_v2.py.
TASK_NEEDLE_CATS = {"synth_kv", "synth_niah", "qa_multidoc"}
V2_NEEDLE_CATS = {"synth_niah"}


def _tokenizer():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("google/gemma-3-4b-pt")
    except Exception as exc:  # offline and not in the HF cache
        pytest.skip(f"gemma tokenizer unavailable: {exc}")


@pytest.fixture(scope="module")
def tok():
    return _tokenizer()


def _load(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _prompt_text(tok, body: str) -> str:
    """Mirror paper_bench.run_paper_bench exactly: chat template when the tokenizer
    has one (gemma-pt has none, so the raw body is used), else the raw body."""
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": body}],
                                       tokenize=False, add_generation_prompt=True)
    return body


def _window_text(tok, body: str, cap: int, cue: str = "") -> str:
    """add_special_tokens=False, then truncate_ids(side='left') = keep last ``cap``."""
    ids = tok(_prompt_text(tok, body) + cue, add_special_tokens=False).input_ids
    kept = ids[-cap:]  # oracle.truncate_ids(side="left")
    return tok.decode(kept, skip_special_tokens=True)


def _items(path: Path, cats: set):
    out = [(it["idx"], str(it["gold"]), it["messages"][-1]["content"])
           for it in _load(path)
           if it.get("category") in cats and it.get("gold")]
    assert out, f"no guarded items found in {path}"
    return out


_TASK_ITEMS = _items(ROOT / "data" / "task_suite.jsonl", TASK_NEEDLE_CATS)
_V2_ITEMS = _items(ROOT / "data" / "test_set_v2.jsonl", V2_NEEDLE_CATS)


@pytest.mark.parametrize("idx,gold,body", _TASK_ITEMS, ids=[str(i) for i, _, _ in _TASK_ITEMS])
def test_task_suite_gold_survives_384_left_truncation(tok, idx, gold, body):
    window = _window_text(tok, body, CAP_TASK, cue="\nAnswer:")
    assert _norm(str(gold)) in _norm(window), f"gold {gold!r} dropped from the {CAP_TASK}-token window (idx {idx})"


@pytest.mark.parametrize("idx,gold,body", _V2_ITEMS, ids=[str(i) for i, _, _ in _V2_ITEMS])
def test_suite_v2_needle_survives_1024_left_truncation(tok, idx, gold, body):
    window = _window_text(tok, body, CAP_X3)
    assert _norm(str(gold)) in _norm(window), f"needle {gold!r} dropped from the {CAP_X3}-token window (idx {idx})"


def test_prompt_tokenizations_do_not_use_add_special_tokens_true():
    """Every prompt-text tokenization in backend/app must pass add_special_tokens=False:
    apply_chat_template already embeds the model's special tokens, so True can add a
    second BOS and silently shift positions (err.md 4.1 unification)."""
    offenders = []
    for py in (ROOT / "backend" / "app").glob("*.py"):
        for no, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if "add_special_tokens=True" in line:
                offenders.append(f"{py.name}:{no}")
    assert not offenders, f"add_special_tokens=True still used at: {offenders}"


def test_add_special_tokens_effect_is_a_constant_bos_prefix(tok):
    """Fact test for the unification (err.md 4.1): with ``add_special_tokens=True`` the
    tokenizer only prepends a constant BOS prefix, so relative positions of every
    token — and hence every published remove/ΔNLL number, which all use False —
    are unaffected; the True sites counted one extra token and served one extra BOS,
    which the unification removes."""
    sample = ("The Eiffel Tower is located in Paris. " * 30 + "Question: Which city?")
    a = tok(sample, add_special_tokens=False).input_ids
    b = tok(sample, add_special_tokens=True).input_ids
    assert len(b) - len(a) in (0, 1), f"unexpected prefix growth {len(a)} -> {len(b)}"
    if len(b) == len(a) + 1:
        assert b[1:] == a, "True does not merely prepend a constant prefix"
