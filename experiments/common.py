"""Shared helpers: paths, atomic JSON, environment fingerprint, raw-array store, OOM retry."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "backend"


def ensure_backend_path() -> None:
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))


def out_root() -> Path:
    p = Path(os.environ.get("FUTUREKL_OUT") or (REPO / "experiments_out"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def step_dir(name: str) -> Path:
    d = out_root() / name
    (d / "raw").mkdir(parents=True, exist_ok=True)
    return d


def sanitize(o: Any) -> Any:
    """Make an object strict-JSON serialisable (numpy -> python, NaN/inf -> None)."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(sanitize(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint() -> dict:
    fp: Dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": platform.python_version(),
                          "platform": platform.platform(), "numpy": np.__version__}
    for mod in ("torch", "transformers", "scipy", "sklearn"):
        try:
            m = __import__(mod)
            fp[mod] = getattr(m, "__version__", "?")
        except Exception:
            fp[mod] = None
    try:
        import torch
        fp["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            fp["gpu"] = torch.cuda.get_device_name(0)
            fp["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:
        pass
    try:
        fp["git_commit"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                          capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        fp["git_commit"] = None
    for k in ("FUTUREKL_USE_CACHE", "FUTUREKL_ORACLE_USE_CACHE_ARG", "FUTUREKL_TRUNCATE_SIDE",
              "FUTUREKL_MODEL", "FUTUREKL_DTYPE",
              "FUTUREKL_BATCH", "FUTUREKL_BATCH_TOKENS", "FUTUREKL_SUITE_PATH", "FUTUREKL_FAKE"):
        fp[k] = os.environ.get(k)
    return fp


def save_result(name: str, result: dict, status: str = "ok", error: str | None = None,
                synthetic: bool = False) -> Path:
    path = step_dir(name) / "result.json"
    write_json(path, {"name": name, "status": status, "error": error, "synthetic": synthetic,
                      "fingerprint": fingerprint(), "result": result})
    return path


def load_result(name: str) -> dict | None:
    p = out_root() / name / "result.json"
    return read_json(p) if p.exists() else None


# ---------------------------------------------------------------------------- raw per-prompt store
def save_raw(dirpath: Path, key: str, arrays: Dict[str, np.ndarray], meta: dict) -> None:
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    tmp = dirpath / f".{key}.tmp.npz"
    np.savez_compressed(tmp, __meta__=np.array(json.dumps(sanitize(meta))),
                        **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, dirpath / f"{key}.npz")


def raw_exists(dirpath: Path, key: str) -> bool:
    return (Path(dirpath) / f"{key}.npz").exists()


def load_raws(dirpath: Path) -> List[Tuple[dict, Dict[str, np.ndarray]]]:
    out = []
    for f in sorted(Path(dirpath).glob("*.npz")):
        if f.name.startswith("."):
            continue
        try:
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["__meta__"]))
            out.append((meta, {k: z[k] for k in z.files if k != "__meta__"}))
        except Exception:
            continue                       # a half-written file from a killed run is skipped
    return out


def log_error(name: str, key: str, exc: BaseException) -> None:
    with open(step_dir(name) / "errors.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": key, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                             "trace": traceback.format_exc()[-1500:]}, ensure_ascii=False) + "\n")


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def with_oom_retry(fn: Callable[[int], Any], scales=(1, 2, 4, 8)) -> Any:
    """Call fn(scale); on CUDA OOM free memory and retry with batch divided by scale."""
    last: BaseException | None = None
    for sc in scales:
        try:
            return fn(sc)
        except BaseException as e:             # noqa: BLE001  (we re-raise non-OOM)
            if not is_oom(e):
                raise
            last = e
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    raise last  # type: ignore[misc]
