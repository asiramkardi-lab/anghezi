"""Article II: text in (stdin/--params), JSON out (stdout), errors to stderr with exit code != 0.
Usage: echo '{"model_id":"sshleifer/tiny-gpt2","prompt":"..."}' | python -m futurekl.cli oracle"""
from __future__ import annotations
import argparse
import json
import sys

from .config import Settings
from .domain.errors import Cancelled
from .service.handlers_registry import HANDLERS
from .service.jobs import JobContext
from .service.models import ModelProvider


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="futurekl")
    ap.add_argument("kind", choices=sorted(HANDLERS))
    ap.add_argument("--params", help="JSON file (default: stdin)")
    a = ap.parse_args(argv)
    try:
        raw = json.load(open(a.params, encoding="utf-8") if a.params else sys.stdin)
        s = Settings()
        ctx = JobContext(progress=lambda d, t, m="": print(f"{d}/{t} {m}", file=sys.stderr),
                         should_cancel=lambda: False, models=ModelProvider(s.dtype), code_version=s.code_version)
        json.dump(HANDLERS[a.kind](ctx, raw), sys.stdout, ensure_ascii=False, allow_nan=False)
        return 0
    except (ValueError, Cancelled, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
