"""بستهٔ بازتولیدِ نتایج را می‌سازد: `results/results_pack.tar.gz`.

چه چیزی داخل بسته است:
  - متن‌هایِ رسمی: `رساله_نهایی.md`، `claude.md`، `خلاصه_نتایج.md`، `DOCS_AUDIT.md`
  - هر JSON سطح‌یکِ `results/` (خلاصهٔ آزمون‌ها، ممیزی‌ها، شناسنامهٔ سوئیت‌ها)
  - خام‌ها و لاگ‌هایِ سه اجرایِ اصلی و دو اجرایِ سوئیت v2
  - لاگِ زنجیره‌هایِ GPU و لاگِ ابزارها
  - `MANIFEST.json` با SHA-256 و اندازهٔ هر فایل (در `results/results_pack_manifest.json`)

اجرا:  backend/.venv/bin/python tools/build_results_pack.py
خرج:  results/results_pack.tar.gz  و  results/results_pack_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "results_pack.tar.gz"
MANIFEST_OUT = RESULTS / "results_pack_manifest.json"

# متن‌هایِ رسمیِ رساله
DOCS = ["رساله_نهایی.md", "claude.md", "خلاصه_نتایج.md", "DOCS_AUDIT.md"]

# پوشه‌هایِ خام، با عمقِ محدود تا حجمِ بسته معقول بماند
RAW_DIRS = [
    "experiments_full_20261120",
    "experiments_suitev2",
    "pass2_logs",
]
RAW_SUFFIXES = {".json", ".jsonl", ".log", ".npz", ".md"}
RAW_MAX_BYTES = 60 * 1024 * 1024  # هر فایلِ خامِ بزرگ‌تر از این، بیرون می‌ماند

CHAIN_GLOBS = ["pass*_chain.log"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect() -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    skipped: list[str] = []
    for name in DOCS:
        p = ROOT / name
        if p.exists():
            files.append(p)
        else:
            skipped.append(f"missing doc: {name}")
    if RESULTS.is_dir():
        files += sorted(p for p in RESULTS.glob("*.json") if p.is_file())
        for pattern in CHAIN_GLOBS:
            files += sorted(RESULTS.glob(pattern))
        for sub in RAW_DIRS:
            d = RESULTS / sub
            if not d.is_dir():
                skipped.append(f"missing dir: results/{sub}")
                continue
            for p in sorted(d.rglob("*")):
                if not p.is_file() or p.suffix not in RAW_SUFFIXES:
                    continue
                if p.stat().st_size > RAW_MAX_BYTES:
                    skipped.append(f"too large: {p.relative_to(ROOT)}")
                    continue
                files.append(p)
    # بدونِ تکرار، با ترتیبِ پایدار
    seen: set[str] = set()
    unique: list[Path] = []
    for p in files:
        key = str(p.relative_to(ROOT))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique, skipped


def main() -> int:
    if not RESULTS.is_dir():
        raise SystemExit(f"no results dir at {RESULTS}")
    files, skipped = collect()
    if not files:
        raise SystemExit("nothing to pack — run the experiments first")

    members = []
    with tarfile.open(OUT, "w:gz") as tar:
        for p in files:
            arc = str(p.relative_to(ROOT))
            tar.add(p, arcname=arc)
            members.append(
                {"path": arc, "bytes": p.stat().st_size, "sha256": sha256(p)}
            )

    manifest = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": str(Path.home().name),
        "n_files": len(members),
        "bytes_total": sum(m["bytes"] for m in members),
        "sha256sums": "".join(f"{m['sha256']}  {m['path']}\n" for m in members),
        "skipped": skipped,
        "files": members,
    }
    MANIFEST_OUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"packed {len(members)} files -> {OUT.name} "
          f"({OUT.stat().st_size / 1e6:.1f} MB, raw {manifest['bytes_total'] / 1e6:.1f} MB)")
    if skipped:
        print("skipped:", *skipped[:10], sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
