"""Job handlers. torch is imported lazily so the API/tests run without it."""
from __future__ import annotations
import statistics
import time
from typing import Any

import numpy as np

from ..api.schemas import OracleParams, SanityParams
from ..domain.errors import Cancelled, SkipItem
from ..domain.selection import select_groups
from ..domain.verdict import sanity_verdict

BF16_NOTE = {"key": "bf16", "text": "قدرمطلق ΔNLL زیر تأثیر نویز دقت bf16 است؛ فقط مقایسه‌های نسبی درون یک مدل معتبرند."}


def _fingerprint(ctx, p, lm, m_eff=None) -> dict:
    return {"model_id": p.model_id, "dtype": lm.dtype, "device": lm.device, "semantics": p.semantics,
            "kl_direction": p.kl_direction, "sink": p.sink, "m": p.m, "m_eff": m_eff,
            "code_version": ctx.code_version}


def prepare_prompt(tok, text: str, max_tokens: int, truncate: bool):
    """Tokenise; if too long either reject (default) or keep BOS + tail (explicit flag)."""
    import torch
    ids = tok(text, return_tensors="pt").input_ids[0]
    if ids.numel() <= max_tokens:
        return ids, False
    if not truncate:
        raise SkipItem(f"طول {ids.numel()} از سقف {max_tokens} بیشتر است (truncate=false)")
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and ids[0].item() == bos:
        ids = torch.cat([ids[:1], ids[-(max_tokens - 1):]])
    else:
        ids = ids[-max_tokens:]
    return ids, True


def _reference(lm, ids, p, text_cont: str | None = None):
    from ..domain.oracle import greedy_continuation
    if text_cont:
        import torch
        y = lm.tokenizer(text_cont, add_special_tokens=False, return_tensors="pt").input_ids[0][: p.m]
    else:
        y = greedy_continuation(lm.model, ids, p.m, getattr(lm.tokenizer, "eos_token_id", None))
    if y.numel() < p.min_m_eff:
        raise SkipItem(f"ادامهٔ مرجع کوتاه است (m_eff={y.numel()} < {p.min_m_eff})")
    return y


def run_oracle(ctx, raw: dict) -> dict:
    from ..domain.oracle import OracleConfig, compute_importance
    t0 = time.time()
    p = OracleParams(**raw)
    lm = ctx.models.get(p.model_id)
    ids, truncated = prepare_prompt(lm.tokenizer, p.prompt, p.max_tokens, p.truncate)
    if ids.numel() <= p.sink:
        raise ValueError(f"prompt فقط {ids.numel()} token دارد؛ باید بیشتر از SINK={p.sink} باشد")
    y = _reference(lm, ids, p, p.continuation)
    cfg = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
    res = compute_importance(lm.model, ids, y, cfg, on_progress=lambda d, t: ctx.progress(d, t, "محاسبهٔ اهمیت token‌ها"),
                             should_cancel=ctx.should_cancel)
    imp = res.importance.numpy()
    fin = np.isfinite(imp)
    order = np.argsort(-np.where(fin, imp, -np.inf), kind="stable")
    rank = np.full(len(imp), 0, dtype=int)
    rank[order[: fin.sum()]] = np.arange(1, fin.sum() + 1)
    tok = lm.tokenizer
    tokens = [{"i": i, "id": int(t), "text": tok.decode([int(t)]), "is_sink": i < p.sink,
               "score": float(imp[i]) if fin[i] else None, "rank": int(rank[i]) if fin[i] else None}
              for i, t in enumerate(ids.tolist())]
    limits = [BF16_NOTE, {"key": "semantics", "text": "نمره‌ها فقط درون همین معناشناسی (%s) معتبرند." % p.semantics},
              {"key": "position_confound", "text": "نمرهٔ oracle با position همبستگی بالا دارد (در گزارش‌ها ≈ +0٫۶۹)؛ آن را «وزن زبانی خالص» تفسیر نکنید."}]
    if truncated:
        limits.append({"key": "truncated", "text": f"prompt برای رسیدن به سقف {p.max_tokens} token بریده شد."})
    return {"tokens": tokens, "n_tokens": int(ids.numel()), "m_eff": res.m_eff, "truncated": truncated,
            "continuation_text": tok.decode(y.tolist()), "warnings": lm.warnings, "limitations": limits,
            "timing_s": round(time.time() - t0, 2), "fingerprint": _fingerprint(ctx, p, lm, res.m_eff)}


def run_sanity(ctx, raw: dict) -> dict:
    import torch
    from ..domain.oracle import OracleConfig, compute_importance, mean_nll
    p = SanityParams(**raw)
    lm = ctx.models.get(p.model_id)
    cfg = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
    rows: list[dict[str, Any]] = []
    top, rnd, bot, lengths = [], [], [], []
    for i, text in enumerate(p.items):
        if ctx.should_cancel():
            raise Cancelled()
        try:
            ids, truncated = prepare_prompt(lm.tokenizer, text, p.max_tokens, True)
            if ids.numel() <= p.sink + 1:
                raise SkipItem("prompt خیلی کوتاه است")
            y = _reference(lm, ids, p)
            res = compute_importance(lm.model, ids, y, cfg, should_cancel=ctx.should_cancel)
            g = select_groups(res.importance.numpy(), p.sink, p.frac, p.seed + i)
            base = mean_nll(lm.model, ids, y, [], p.semantics)
            d = {k: mean_nll(lm.model, ids, y, v, p.semantics) - base for k, v in g.items()}
            top.append(d["top"]); rnd.append(d["random"]); bot.append(d["bottom"]); lengths.append(int(ids.numel()))
            rows.append({"index": i, "n_tokens": int(ids.numel()), "m_eff": res.m_eff, "truncated": truncated,
                         "dnll_top": d["top"], "dnll_random": d["random"], "dnll_bottom": d["bottom"],
                         "k": len(g["top"])})
        except SkipItem as e:
            rows.append({"index": i, "skipped_reason": str(e)})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"index": i, "skipped_reason": "کمبود حافظهٔ GPU (حتی با batch=1)"})
        ctx.progress(i + 1, len(p.items), f"آیتم {i + 1} از {len(p.items)}")
    verdict = sanity_verdict(top, rnd, bot, alpha=p.alpha)
    limits = [BF16_NOTE, {"key": "semantics", "text": "مقایسه فقط درون یک معناشناسی و یک مدل معتبر است."}]
    if lengths and statistics.median(lengths) < 512:
        limits.append({"key": "saturation", "text": "prompt‌ها کوتاه‌اند؛ خطر «اشباع آسیب» (حذف تصادفی هم به‌اندازهٔ حذف مهم‌ها خراب می‌کند)."})
    if 0 < len(lengths) < 30:
        limits.append({"key": "small_n", "text": f"فقط {len(lengths)} آیتم معتبر؛ برای ادعای قوی n بیشتر (≥۳۰) لازم است."})
    skipped = sum(1 for r in rows if "skipped_reason" in r)
    if skipped:
        limits.append({"key": "skipped", "text": f"{skipped} آیتم با دلیل رد شد (جزئیات در جدول)."})
    return {"items": rows, "verdict": verdict, "warnings": lm.warnings, "limitations": limits,
            "fingerprint": _fingerprint(ctx, p, lm)}


HANDLERS = {"oracle": run_oracle, "verify.sanity": run_sanity}
