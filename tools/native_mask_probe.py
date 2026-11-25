#!/usr/bin/env python3
"""کاوش «ماسک بومیِ هر لایه» (بازبین ۲۵ نوامبر §۲٫۳).

پرسش داور: جدولِ رسمیِ رساله اهمیتِ هر روش را با ماسکِ رأی‌شدۀ سراسری می‌سنجد
(یک keep-set برایۀ همهٔ لایه‌ها)، اما خودِ روش‌ها لایه‌محورند — هر لایه مجموعهٔ
خودش را نگه می‌دارد و PyramidKV/AdaKV بودجۀ متفاوتی به هر لایه می‌دهند. اینجا
همان ΔNLL را با ماسکِ بومیِ هر لایه (علت وایه ∧ keep-setِ همان لایه ∪ پنجرۀ
لغزندۀ بومی؛ کش و جایگاه‌ها کامل) دوباره می‌سنجیم و با ΔNLLِ مسیرِ رأی مقایسه
می‌کنیم.

روش‌ها: snapkv/h2o (بودجۀ یکنواخت → باید تقریباً برابر بمانند؛ شاهدِ سلامتِ
ابزار) + pyramidkv/adakv/duo_attention/lukv/fastgen (برچسب ◐).

گام گزارشِ خالص است (بدونِ آستانه). اجرا (GPU، پس از زنجیرهٔ ۹):
  FUTUREKL_TRUNCATE_SIDE=left backend/.venv/bin/python tools/native_mask_probe.py --n 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "results" / "native_mask_probe.json"
METHODS = ["snapkv", "h2o", "pyramidkv", "adakv", "duo_attention", "lukv", "fastgen"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--cap", type=int, default=384)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--min-n", type=int, default=128,
                    help="حداقلِ طولِ پرسش؛ زیرِ ~۲×پنجره، پنجرۀ مشاهدۀ روش‌ها نیمی از متن را برده و مقایسه منحرف می‌شود")
    ap.add_argument("--model", default="google/gemma-3-4b-pt")
    a = ap.parse_args()

    import torch
    from scipy.stats import spearmanr
    from app import config
    from app.kv_bridge import score_kv_methods
    from app.oracle import generate_ref, config_max_len, truncate_ids
    from app.paper_bench import _suite_prompts
    from app.policies import nll_for_policy_native
    from app.runner import ModelManager

    dev = torch.device(config.DEVICE)
    model, tok = ModelManager.get(a.model)
    cfg_max = config_max_len(model.config)
    prompts = _suite_prompts(a.n, 11, "")

    per_prompt = []
    t0 = time.time()
    for k, pr in enumerate(prompts):
        text = tok.apply_chat_template(
            [{"role": "user", "content": pr["text"]}], tokenize=False,
            add_generation_prompt=True) if getattr(tok, "chat_template", None) else pr["text"]
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
        ids = truncate_ids(ids, a.cap, config.TRUNCATE_SIDE).to(dev)   # paper_bench protocol
        N = ids.shape[1]
        if N < a.min_n:
            print(f"[{k}] skip short N={N}", flush=True)
            continue
        m = max(4, min(a.m, config.MAX_M, cfg_max - N - 4))
        y_ref, m_eff = generate_ref(model, tok, ids, m)
        res = score_kv_methods(model, ids, y_ref, m, m_eff, METHODS, N, a.frac,
                               export_layer_masks=True)
        row_out = {"idx": k, "category": pr.get("category", ""), "N": int(N),
                   "nll_ref": res["nll_ref"], "methods": {}}
        for row in res["methods"]:
            masks = np.asarray(row.pop("layer_masks"), dtype=bool)   # (L, N)
            heads = row.pop("layer_head_masks", None)
            nll_nat, _ = nll_for_policy_native(model, ids, y_ref, masks, m, m_eff)
            kept = np.asarray(row["kept"], dtype=bool)
            rho = spearmanr(masks.mean(axis=0), kept.astype(float)).statistic
            entry = {
                "delta_nll_vote": row["delta_nll"],
                "delta_nll_native": round(float(nll_nat - res["nll_ref"]), 6),
                "global_kept_frac": row["kept_fraction"],
                "per_layer_mean_kept_frac": round(float(masks.mean()), 4),
                "per_layer_kept_std_frac": round(float(masks.sum(axis=1).std() / N), 4),
                "rho_layermean_vs_globalkept": None if not np.isfinite(rho) else round(float(rho), 4),
            }
            if heads is not None:
                hm = np.asarray(heads, dtype=bool)                   # (L, H, N)
                nll_h, _ = nll_for_policy_native(model, ids, y_ref, hm, m, m_eff)
                entry["delta_nll_native_head"] = round(float(nll_h - res["nll_ref"]), 6)
                entry["per_head_mean_kept_frac"] = round(float(hm.mean()), 4)
            row_out["methods"][row["method"]] = entry
        per_prompt.append(row_out)
        print(f"[{k}] done N={N} ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for nm in METHODS:
        ds = [(p["methods"][nm]["delta_nll_native"] - p["methods"][nm]["delta_nll_vote"])
              for p in per_prompt if nm in p["methods"]]
        dh = [(p["methods"][nm]["delta_nll_native_head"] - p["methods"][nm]["delta_nll_vote"])
              for p in per_prompt if "delta_nll_native_head" in p["methods"].get(nm, {})]
        if ds:
            summary[nm] = {"n": len(ds),
                           "mean_native_minus_vote": round(float(np.mean(ds)), 6),
                           "median": round(float(np.median(ds)), 6),
                           "native_worse_count": int(sum(1 for d in ds if d > 0)),
                           "native_better_count": int(sum(1 for d in ds if d < 0))}
        if dh:
            summary[nm]["n_head"] = len(dh)
            summary[nm]["mean_native_head_minus_vote"] = round(float(np.mean(dh)), 6)
            summary[nm]["median_head"] = round(float(np.median(dh)), 6)
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": a.model,
           "n_prompts": len(per_prompt), "frac": a.frac, "cap": a.cap, "m": a.m,
           "min_n": a.min_n,
           "methods": METHODS, "summary": summary, "per_prompt": per_prompt,
           "verdict": "report_only"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
