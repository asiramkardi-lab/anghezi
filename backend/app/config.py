# Future-KL Lab backend configuration.
#
# The one rule that makes this app "real" instead of a mockup:
#   * Models and datasets are resolved through Hugging Face, cache-first.
#   * Every importance number is measured by recomputing logits under an
#     intervention (leave-one-out Future-KL) - no hardcoded constants.
import os
from pathlib import Path

# --------------------------------------------------------------------------- HF cache
# First choice: the big shared CEPHFS cache (fast, offline-friendly). Fall back to the
# per-user cache when the shared volume is not mounted. Overridable with FUTUREKL_HF_CACHE.
_CEPHFS_HF = Path("/mnt/cephfs/.cache/huggingface")
_DEFAULT_HF = Path.home() / ".cache" / "huggingface"

HF_HOME: Path = (
    Path(os.environ["FUTUREKL_HF_CACHE"]) if os.environ.get("FUTUREKL_HF_CACHE") else
    (_CEPHFS_HF if _CEPHFS_HF.exists() else _DEFAULT_HF)
)
HF_HUB_CACHE = HF_HOME / "hub"
HF_DATASETS_CACHE = HF_HOME / "datasets"

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_DATASETS_CACHE))

# --------------------------------------------------------------------------- GPU
# Default GPU (user-selected): index 0. Override with FUTUREKL_GPU (e.g. FUTUREKL_GPU=1
# to force the other card) — the env always wins. run.sh exports the same default.
def _gpu_count() -> int:
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        # NOTE: --query-gpu=count returns "1" PER GPU (not the total) — use line count of index.
        return len([l for l in out if l.strip()])
    except Exception:
        return 2


def _prefer_gpu() -> int | None:
    if os.environ.get("FUTUREKL_GPU"):
        return int(os.environ["FUTUREKL_GPU"])          # explicit override wins
    if _gpu_count() >= 2:
        return 0                                        # default GPU (user chose index 0)
    return 0

GPU_INDEX: int = _prefer_gpu()
DEVICE: str = f"cuda:{GPU_INDEX}" if GPU_INDEX is not None else "cpu"

# --------------------------------------------------------------------------- results store
# [v2 patch] default is now relative to the repo (was the author's personal absolute path).
_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = Path(os.environ.get("FUTUREKL_RESULTS", str(_REPO_ROOT / "results")))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- defaults / safety
# Shared GPU (PTEB/vLLM run on it too) -> keep budgets modest by default.
DEFAULT_MODEL = os.environ.get("FUTUREKL_MODEL", "google/gemma-3-4b-pt")
FAST_MODEL = "google/gemma-3-1b-pt"
DEFAULT_M = 100
DEFAULT_MAX_UNITS = 48
# [v2] overridable so the orchestrator can retry after CUDA OOM with smaller batches
DEFAULT_BATCH_TOKENS = int(os.environ.get("FUTUREKL_BATCH_TOKENS", "24000"))
DEFAULT_BATCH = int(os.environ.get("FUTUREKL_BATCH", "6"))
DEFAULT_FRAC = 0.2
MAX_PROMPT_TOKENS = 1024      # hard cap for oracle runs

# [v2 patch] --- two knobs that the thesis found under-specified -------------------------
# USE_CACHE_MODE controls what the three oracle schemes (remove/evict/zero) pass as
# ``use_cache`` to the model forward:
#   "false" (default) -> use_cache=False   (what the original code did; keeps old numbers comparable)
#   "omit" (legacy alias: "unset") -> argument not passed (what thesis rule 5 claimed;
#                        transformers>=5 may pick a different attention kernel, shifting logits ~1e-2)
# The key name follows the thesis (پیوست الف، مورد 29); FUTUREKL_USE_CACHE is kept as a legacy
# alias so earlier scripts keep working. Experiment X1 measures the difference.
USE_CACHE_MODE: str = (os.environ.get("FUTUREKL_ORACLE_USE_CACHE_ARG")
                       or os.environ.get("FUTUREKL_USE_CACHE", "false")).strip().lower()
if USE_CACHE_MODE == "unset":                       # legacy spelling of omit
    USE_CACHE_MODE = "omit"
if USE_CACHE_MODE not in ("false", "omit"):
    raise ValueError("FUTUREKL_ORACLE_USE_CACHE_ARG must be 'false' or 'omit'")
USE_CACHE_KW: dict = {"use_cache": False} if USE_CACHE_MODE == "false" else {}

# TRUNCATE_SIDE: which end of an over-long prompt is kept when it is cut to the token cap.
#   "right" (default, original behaviour) -> keep the FIRST tokens (the END of the prompt,
#                                            incl. the question / chat generation prompt, is lost)
#   "left"                                -> keep the LAST tokens (the end is preserved)
TRUNCATE_SIDE: str = os.environ.get("FUTUREKL_TRUNCATE_SIDE", "right").strip().lower()
if TRUNCATE_SIDE not in ("right", "left"):
    raise ValueError("FUTUREKL_TRUNCATE_SIDE must be 'right' or 'left'")
# افق m: سقف نرم. مرزِ واقعی، طولِ کانتکست مدل است (cfg_max - N - 4)؛ این فقط از
# مقادیرِ خارج‌منطق جلوگیری می‌کند. ۴۰۹۶ → m می‌تواند به‌راحتی فراتر از ۱۰۰ برود.
MAX_M = 4096
DTYPE = os.environ.get("FUTUREKL_DTYPE", "bfloat16")

# --------------------------------------------------------------------------- HF API hub
HF_API_BASE = "https://huggingface.co"
# Models offered in the "add model" picker even when not yet cached.
POPULAR_MODELS = [
    "google/gemma-3-4b-pt", "google/gemma-3-1b-pt", "google/gemma-3-4b-it",
    "google/gemma-3-1b-it", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-1.7B",
    "gpt2", "NousResearch/Hermes-3-Llama-3.1-8B",
]
