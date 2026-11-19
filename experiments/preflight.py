"""Pre-flight checks. Exit 0 = ok, 3 = hard failure (the orchestrator aborts), warnings never fail."""
from __future__ import annotations

import os
import shutil
import sys

from . import common


def main() -> int:
    fake = os.environ.get("FUTUREKL_FAKE") == "1"
    hard, warn = [], []
    if sys.version_info < (3, 10):
        hard.append(f"Python >= 3.10 required, found {sys.version.split()[0]}")
    for mod in ("numpy", "scipy", "sklearn"):
        try:
            __import__(mod)
        except Exception:
            hard.append(f"missing python package: {mod}  (pip install scikit-learn scipy numpy)")
    free_gb = shutil.disk_usage(str(common.out_root())).free / 2**30
    if free_gb < 5:
        hard.append(f"only {free_gb:.1f} GB free in the output filesystem")
    elif free_gb < 30:
        warn.append(f"only {free_gb:.1f} GB free (model cache + results may need more)")
    if not fake:
        try:
            import torch
            if not torch.cuda.is_available():
                hard.append("CUDA GPU not available (torch.cuda.is_available() is False)")
            else:
                mem = torch.cuda.get_device_properties(0).total_memory / 2**30
                if mem < 20:
                    warn.append(f"GPU has {mem:.0f} GB; the 8B model and long prompts may OOM (the runner retries with smaller batches)")
        except Exception as e:                                                      # noqa: BLE001
            hard.append(f"torch import failed: {e}")
        try:
            import transformers  # noqa: F401
        except Exception as e:                                                      # noqa: BLE001
            hard.append(f"transformers import failed: {e}")
        common.ensure_backend_path()
        try:
            from app import suite_store
            if not suite_store.SUITE_PATH.exists():
                warn.append(f"suite file missing: {suite_store.SUITE_PATH} (the 'data' step will try to build it)")
        except Exception as e:                                                      # noqa: BLE001
            hard.append(f"backend import failed: {e}")
        if not (os.environ.get("HF_TOKEN") or os.path.exists(os.path.expanduser("~/.cache/huggingface/token"))
                or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
            warn.append("no Hugging Face token found; gated models (Gemma) will fail to download unless already cached")
    for w in warn:
        print("WARN :", w)
    for h in hard:
        print("FAIL :", h)
    print("fingerprint:", {k: v for k, v in common.fingerprint().items() if v})
    return 3 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
