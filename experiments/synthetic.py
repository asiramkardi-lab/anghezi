"""Synthetic raw data with the SAME shapes the GPU collectors produce.
Used by (a) the unit tests and (b) FUTUREKL_FAKE=1 dry runs of run_all.sh, so that the analysis,
the error handling of the orchestrator and the report generator can be exercised without a GPU.
The numbers are fake by construction and every fake result is stamped "synthetic": true."""
from __future__ import annotations

import numpy as np

SINK = 4
CATS = ["synth_niah", "synth_kv", "qa_multidoc", "mcq", "multi_turn"]


def _profile(N, rng, pos_strength, content_strength):
    pos = np.exp(pos_strength * np.arange(N) / N)
    content = rng.gamma(2.0, 1.0, N) ** content_strength
    return pos, content


def make_D(N, m, rng, pos_strength=3.0, content_strength=1.0, noise=0.02):
    pos, content = _profile(N - SINK, rng, pos_strength, content_strength)
    base = (pos * content)[:, None] * rng.uniform(0.5, 1.5, (1, m))
    return (base * (1 + noise * rng.standard_normal(base.shape))).clip(0) * 1e-3


def fake_x1(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        N, m = int(rng.integers(60, 200)), 16
        D = make_D(N, m, rng)
        out.append({"N": N, "D": {"base": D, "repeat": D.copy(),
                                  "batch1": D * (1 + 1e-4 * rng.standard_normal(D.shape)),
                                  "cache_flip": D * (1 + 3e-2 * rng.standard_normal(D.shape))}})
    return out


def fake_x2(n=30, seed=1, pos_strength=3.0, content_strength=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        N, m = int(rng.integers(60, 220)), 16
        pos, _ = _profile(N - SINK, rng, pos_strength, content_strength)
        rem = make_D(N, m, rng, pos_strength, content_strength)
        swap = (pos[:, None] * rng.gamma(8.0, 1 / 8.0, (N - SINK, 1)) * rng.uniform(0.5, 1.5, (1, m))) * 1e-3
        out.append({"N": N, "category": CATS[i % len(CATS)], "remove_D": rem, "swap_D": swap,
                    "h2o": np.r_[np.zeros(SINK), np.exp(-2.0 * np.arange(N - SINK) / N) + 0.1 * rng.random(N - SINK)]})
    return out


def fake_x6(n=10, seed=2):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        N, m = int(rng.integers(60, 200)), 16
        rem = make_D(N, m, rng)
        ev = make_D(N, m, rng, pos_strength=1.0, content_strength=1.5)
        ze = make_D(N, m, rng, pos_strength=2.0)
        san = {}
        for nm, hi in (("remove", 1.5), ("evict", 1.2), ("zero", 1.0)):
            san[nm] = {"top": hi + 0.1 * rng.random(), "random": 0.5 + 0.1 * rng.random(), "bottom": 0.05 * rng.random()}
        out.append({"N": N, "category": CATS[i % len(CATS)], "D": {"remove": rem, "evict": ev, "zero": ze}, "sanity": san})
    return out


def fake_x9(n=8, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        N = int(rng.integers(60, 200))
        base = np.r_[np.zeros(SINK), np.exp(2 * np.arange(N - SINK) / N) * rng.gamma(2, 1, N - SINK)]
        var = {"greedy": {"edit": 0.0, "m_eff": 12, "imp": base}}
        for nm, e in (("sampled_t0.8_s1", 0.3), ("sampled_t0.8_s2", 0.4), ("sampled_t1.2", 0.8), ("forced_alt_first", 0.6)):
            noise = rng.gamma(2, 1, N - SINK) ** (0.3 + e)
            var[nm] = {"edit": e + 0.05 * rng.random(), "m_eff": int(rng.integers(8, 14)),
                       "imp": np.r_[np.zeros(SINK), np.exp(2 * np.arange(N - SINK) / N) * noise]}
        var["sampled_identical"] = {"edit": 0.0, "m_eff": 12, "imp": base.copy()}
        out.append({"id": f"p{i}", "N": N, "category": CATS[i % len(CATS)], "variants": var})
    return out
