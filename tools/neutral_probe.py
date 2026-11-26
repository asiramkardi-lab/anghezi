#!/usr/bin/env python3
"""کاوش مداخلۀ «توکنِ خنثی» (بازبین ۲۵ نوامبر §۲٫۲).

پرسش: بخشِ بزرگی از اهمیتِ `remove` از «تغییرِ بردارهایِ بعدی» می‌آید یا از
«فاصلهٔ مکانیِ توکن تا انتهای متن»؟ `zero` نمی‌تواند تفکیک کند چون بردارِ صفر
خارج از توزیعِ امبدینگ است. اینجا چهار مداخله را روی پرسش‌هایِ یکسان می‌سنجیم:

  remove  : حذفِ فیزیکی (معیارِ رسمیِ داور)
  evict   : ماسکِ توجهی پس از خواندنِ کامل
  zero    : صفرکردنِ امبدینگِ هدف با حفظِ جایگاه
  neutral : جایگزینیِ امبدینگِ هدف با بردارِ میانگینِ واژگان (داخلِ توزیع)

خروجی: نتایجِ همبستگیِ هر پرسش (اسپیرمنِ اهمیت‌ها با هم و با جایگاه) + میانگینِ
بوت‌استرپِ ۹۵٪. گام گزارشِ خالص است (بدونِ آستانه): هدف، جداکردنِ سهمِ «شوکِ
خارج‌ازتوزیع» (فقط zero) از «تغییرِ لایه‌هایِ میانی» (هر سه جایگاه‌محافظ) است.

اجرا (GPU، پس از زنجیرهٔ ۸):
  FUTUREKL_TRUNCATE_SIDE=left backend/.venv/bin/python tools/neutral_probe.py --n 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "results" / "neutral_probe.json"


def boot_ci(xs: np.ndarray, reps: int = 2000, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    means = np.array([xs[rng.integers(0, len(xs), len(xs))].mean() for _ in range(reps)])
    return {"mean": float(xs.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5))}


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cap", type=int, default=384)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--model", default="google/gemma-3-4b-pt")
    ap.add_argument("--out", default=str(OUT), help="output JSON (keep the pinned "
                    "results/neutral_probe.json untouched; use a new file for re-runs)")
    a = ap.parse_args()
    OUT = Path(a.out)

    import torch
    from app import config
    from app.oracle import generate_ref, make_units, run_evict, run_neutral, run_remove, run_zero, truncate_ids, config_max_len
    from app.paper_bench import _suite_prompts
    from app.runner import ModelManager

    dev = torch.device(config.DEVICE)
    model, tok = ModelManager.get(a.model)
    cfg_max = config_max_len(model.config)
    prompts = _suite_prompts(a.n, 11, "")
    schemes = {"remove": run_remove, "evict": run_evict, "zero": run_zero, "neutral": run_neutral}
    from scipy.stats import spearmanr

    per_prompt, errors = [], 0
    for k, pr in enumerate(prompts):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": pr["text"]}], tokenize=False,
                add_generation_prompt=True) if getattr(tok, "chat_template", None) else pr["text"]
            ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
            ids = truncate_ids(ids, a.cap, config.TRUNCATE_SIDE).to(dev)
            N = ids.shape[1]
            if N < 24:
                raise ValueError(f"too short N={N}")
            m = max(4, min(a.m, config.MAX_M, cfg_max - N - 4))
            y_ref, m_eff = generate_ref(model, tok, ids, m)
            units = make_units(N, 0)[1]
            imp = {}
            for nm, fn in schemes.items():
                diffs, _fw = fn(model, ids, y_ref, units, m, m_eff,
                                config.DEFAULT_BATCH_TOKENS, config.DEFAULT_BATCH, "kl")
                imp[nm] = np.asarray(diffs).sum(axis=1)
            pos = np.array([(s + e) / 2 for s, e in units], dtype=float)
            rec = {"idx": pr["idx"], "category": pr["category"], "N": int(N), "m": int(m_eff)}
            for nm in schemes:
                rec[f"rho_{nm}_vs_remove"] = float(spearmanr(imp[nm], imp["remove"]).statistic)
                rec[f"rho_{nm}_vs_pos"] = float(spearmanr(imp[nm], pos).statistic)
            rec["rho_neutral_vs_zero"] = float(spearmanr(imp["neutral"], imp["zero"]).statistic)
            # دورِ هفتمِ بازبین (۲۶ نوامبر): زوج‌هایِ مستقیمِ مداخله‌هایِ مصنوعی با evict
            rec["rho_neutral_vs_evict"] = float(spearmanr(imp["neutral"], imp["evict"]).statistic)
            rec["rho_zero_vs_evict"] = float(spearmanr(imp["zero"], imp["evict"]).statistic)
            per_prompt.append(rec)
            print(f"[{k+1}/{len(prompts)}] idx={pr['idx']} N={N} "
                  f"rho(neutral,remove)={rec['rho_neutral_vs_remove']:.3f} "
                  f"rho(zero,remove)={rec['rho_zero_vs_remove']:.3f}", flush=True)
        except Exception as e:                                          # noqa: BLE001
            errors += 1
            print(f"[{k+1}/{len(prompts)}] FAILED {type(e).__name__}: {e}", flush=True)

    keys = [k for k in (per_prompt[0] if per_prompt else {}) if k.startswith("rho_")]
    summary = {k: boot_ci(np.array([p[k] for p in per_prompt if np.isfinite(p[k])])) for k in keys}
    out = {"model": a.model, "n_prompts_ok": len(per_prompt), "n_errors": errors,
           "cap": a.cap, "m": a.m, "truncate_side": config.TRUNCATE_SIDE,
           "neutral_vector": "mean of input-embedding matrix (in-distribution control)",
           "per_prompt": per_prompt, "summary": summary, "verdict": "report_only"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT} (n_ok={len(per_prompt)}, errors={errors})")
    return 0 if per_prompt else 1


if __name__ == "__main__":
    sys.exit(main())
