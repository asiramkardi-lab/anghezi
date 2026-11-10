"""Canonical handler registry: base (oracle/sanity) + verification/bench/surrogate.

Import THIS from api/app.py and cli.py — never merge inside handlers.py itself
(handlers_ext imports handlers; importing it back would be circular).
"""
from __future__ import annotations

from .handlers import HANDLERS as BASE_HANDLERS
from .handlers_ext import run_bench, run_cross_model, run_learned_train, run_stability

HANDLERS = {**BASE_HANDLERS, "verify.stability": run_stability,
            "verify.cross_model": run_cross_model, "bench": run_bench,
            "learned.train": run_learned_train}
