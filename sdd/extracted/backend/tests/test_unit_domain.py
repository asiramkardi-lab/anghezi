import numpy as np
import pytest
from futurekl.domain import metrics as M
from futurekl.domain.selection import budget_k, select_groups
from futurekl.domain.verdict import sanity_verdict, wilcoxon_greater


def test_spearman_perfect_and_reverse():
    a = np.arange(10.0)
    assert M.spearman(a, a) == pytest.approx(1.0)
    assert M.spearman(a, -a) == pytest.approx(-1.0)

def test_constant_scores_undefined():
    assert M.spearman(np.ones(10), np.arange(10.0)) is None
    assert M.kendall(np.arange(10.0), np.ones(10)) is None

def test_nan_filtered_and_too_few():
    a = np.array([np.nan, 1, 2, 3, 4.0]); b = np.array([9, 1, 2, 3, 4.0])
    assert M.spearman(a, b) == pytest.approx(1.0)
    assert M.spearman([1.0, 2.0], [1.0, 2.0]) is None

def test_top_indices_ties_by_index():
    s = np.array([1.0, 3.0, 3.0, 2.0])
    assert list(M.top_indices(s, 2)) == [1, 2]

def test_jaccard_recall():
    assert M.jaccard([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5)
    assert M.jaccard([], []) is None
    assert M.recall_at_k([1, 2, 3, 4], [1, 2]) == pytest.approx(0.5)

def test_budget_k():
    assert budget_k(100, 0.2) == 20
    assert budget_k(3, 0.2) == 1                      # at least one
    with pytest.raises(ValueError): budget_k(10, 0.6)
    with pytest.raises(ValueError): budget_k(10, 0)

def test_groups_exclude_sink_disjoint_seeded():
    s = np.r_[np.full(4, np.nan), np.arange(46.0)]
    g1, g2 = select_groups(s, 4, 0.2, 7), select_groups(s, 4, 0.2, 7)
    assert g1 == g2
    assert all(i >= 4 for k in g1 for i in g1[k])
    assert not set(g1["top"]) & set(g1["bottom"])
    assert len(g1["top"]) == len(g1["random"]) == len(g1["bottom"]) == 9
    assert g1["top"][-1] == 49 and g1["bottom"][0] == 4

def test_groups_too_few_candidates():
    with pytest.raises(ValueError): select_groups(np.array([np.nan] * 4 + [1.0]), 4, 0.2, 0)

def test_verdict_strong():
    rng = np.random.default_rng(0)
    r = rng.uniform(0.3, 0.6, 12); t = r + rng.uniform(0.5, 1.0, 12); b = r * 0.05
    v = sanity_verdict(t, r, b)
    assert v["label"] == "strong" and v["order_ok"] and v["p_top_gt_random"] < 0.05

def test_verdict_weak_inverted_nosignal_insufficient():
    r = np.array([1, 2, 3, 4, 5, 6.0])
    assert sanity_verdict(r + 0.01 * np.array([1, -1, 1, -1, 1, 1]), r, r * 0.1)["label"] in {"weak", "strong", "no_signal"}
    assert sanity_verdict(r - 1, r, r * 0.1)["label"] == "inverted"
    assert sanity_verdict(r, r, r)["label"] == "no_signal"          # all differences zero
    assert sanity_verdict(r[:4] + 1, r[:4], r[:4] * 0)["label"] == "insufficient"

def test_wilcoxon_min_p_for_n5_one_sided():
    x = np.arange(1, 6.0) + 1; y = np.arange(1, 6.0)
    assert wilcoxon_greater(x, y) == pytest.approx(0.03125)      # matches p=.031 in reports (n=5)
    assert wilcoxon_greater([], []) == 1.0
