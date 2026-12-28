"""Download the small from-scratch reference checkpoints (HF cache)."""
from pathlib import Path

TOKEN_FILE = Path("/home/arahnema/sources/ai/ft/data/hf/.env")


def hf_token():
    if not TOKEN_FILE.exists():
        return None
    for line in TOKEN_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if "TOKEN" in k.upper() or k.strip() in ("hf_token", "HF_TOKEN"):
            return v.strip().strip('"').strip("'")
    return None


def main():
    from huggingface_hub import snapshot_download

    tok = hf_token()
    for mid in [
        "Qwen/Qwen3-0.6B",
        "google/gemma-3-270m",
        "google/gemma-3-270m-it",
        "gpt2",
    ]:
        try:
            p = snapshot_download(mid, token=tok, ignore_patterns=["*.md", "*.png", "*.jpg", "*.webp", "*.h5", "*.msgpack", "*.ot"])
            print("OK", mid, p, flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", mid, type(e).__name__, str(e)[:300], flush=True)


if __name__ == "__main__":
    main()
