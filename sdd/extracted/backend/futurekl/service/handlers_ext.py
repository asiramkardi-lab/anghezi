"""T050/T051/T060/T061/T070/T071 — verification, bench and surrogate handlers.

Imported by handlers.py and merged into HANDLERS. torch stays lazy (Article III).
"""
from __future__ import annotations
import time
from typing import Any

import numpy as np

from ..api.schemas import BenchParams, CrossModelParams, LearnedTrainParams, StabilityParams
from ..domain.errors import Cancelled, SkipItem
from ..domain.methods import REGISTRY, keep_for
from ..domain.metrics import jaccard, kendall, recall_at_k, spearman, top_indices
from ..domain.selection import budget_k, candidate_indices
from .handlers import BF16_NOTE, _fingerprint, _reference, prepare_prompt


def _sampled(lm, ids, p, seed: int):
    import torch
    torch.manual_seed(seed)      # transformers>=5: per-call generator kwarg removed
    out = lm.model.generate(input_ids=ids[None].cpu(), max_new_tokens=p.m, do_sample=True,
                            temperature=1.0, top_k=0, eos_token_id=lm.tokenizer.eos_token_id,
                            pad_token_id=lm.tokenizer.pad_token_id or 0)
    return out[0, ids.numel() + 1:].cpu()


def _maps_for(lm, ids, p, modes: dict[str, Any]):
    """(N,) float64 importance per continuation mode; skips modes with short continuations."""
    from ..domain.oracle import OracleConfig, compute_importance
    from ..domain.oracle import greedy_continuation
    import torch
    out = {}
    for name, y in modes.items():
        if y is None or y.numel() < p.min_m_eff:
            continue
        if name == "greedy" and y.numel() == 0:
            continue
        cfg = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
        out[name] = compute_importance(lm.model, ids, y, cfg).importance.numpy()
    return out


def run_stability(ctx, raw: dict) -> dict:
    import torch
    from ..domain.oracle import greedy_continuation
    p = StabilityParams(**raw)
    lm = ctx.models.get(p.model_id)
    pairs = ["greedy|sampled", "greedy|gold", "sampled|gold"]
    rows, exceptions = [], []
    for i, text in enumerate(p.items):
        if ctx.should_cancel():
            raise Cancelled()
        try:
            ids, truncated = prepare_prompt(lm.tokenizer, text, p.max_tokens, True)
            if ids.numel() <= p.sink + 1:
                raise SkipItem("prompt خیلی کوتاه است")
            eos = getattr(lm.tokenizer, "eos_token_id", None)
            modes: dict[str, Any] = {"greedy": greedy_continuation(lm.model, ids, p.m, eos),
                                     "sampled": _sampled(lm, ids, p, p.sample_seed + i)}
            if p.gold and i < len(p.gold) and p.gold[i] and p.gold[i].strip():
                modes["gold"] = lm.tokenizer(p.gold[i], add_special_tokens=False,
                                             return_tensors="pt").input_ids[0][: p.m]
            else:
                modes["gold"] = None
            maps = _maps_for(lm, ids, p, modes)
            row: dict[str, Any] = {"index": i, "n_tokens": int(ids.numel()),
                                   "modes": sorted(maps), }
            for pair in pairs:
                a, b = pair.split("|")
                if a in maps and b in maps:
                    rho = spearman(maps[a], maps[b])
                    jac = _top_jaccard(maps[a], maps[b], p.sink, 0.2)
                    row[pair] = {"rho": rho, "jaccard": jac}
                    if rho is not None and rho < p.flag_below:
                        exceptions.append({"index": i, "pair": pair, "rho": rho})
            rows.append(row)
        except SkipItem as e:
            rows.append({"index": i, "skipped_reason": str(e)})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"index": i, "skipped_reason": "کمبود حافظهٔ GPU"})
        ctx.progress(i + 1, len(p.items), f"آیتم {i + 1} از {len(p.items)}")
    means = {}
    for pair in pairs:
        vals = [r[pair]["rho"] for r in rows if isinstance(r.get(pair), dict) and r[pair]["rho"] is not None]
        if vals:
            means[pair] = {"rho_mean": float(np.mean(vals)), "n": len(vals)}
    return {"items": rows, "means": means, "exceptions": exceptions,
            "flag_below": p.flag_below, "warnings": lm.warnings,
            "limitations": [BF16_NOTE,
                            {"key": "stability_scope",
                             "text": "پایداری تنها نسبت به ادامهٔ مرجع است، نه نسبت به معناشناسی مداخله."}],
            "fingerprint": _fingerprint(ctx, p, lm)}


def _top_jaccard(sa, sb, sink: int, frac: float):
    n = len(sa)
    k = budget_k(max(n - sink, 1), frac)
    ca, cb = candidate_indices(sa, sink), candidate_indices(sb, sink)
    ta, tb = top_indices(sa, k, ca), top_indices(sb, k, cb)
    return jaccard(ta, tb)


def run_cross_model(ctx, raw: dict) -> dict:
    from ..domain.oracle import OracleConfig, compute_importance, greedy_continuation
    p = CrossModelParams(**raw)
    lm_a, lm_b = ctx.models.get(p.model_ids[0]), ctx.models.get(p.model_ids[1])
    cfg_a = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
    rows, rhos, jacs = [], [], []
    for i, text in enumerate(p.items):
        if ctx.should_cancel():
            raise Cancelled()
        ids_a, _ = prepare_prompt(lm_a.tokenizer, text, p.max_tokens, True)
        ids_b, _ = prepare_prompt(lm_b.tokenizer, text, p.max_tokens, True)
        if ids_a.tolist() != ids_b.tolist():
            raise ValueError(
                "tokenization دو مدل یکسان نیست؛ مقایسهٔ نمره‌ها بی‌معنا است. "
                "(chat template یا vocab متفاوت است — از یک tokenizer مشترک استفاده کنید)")
        if ids_a.numel() <= p.sink + 1:
            rows.append({"index": i, "skipped_reason": "prompt خیلی کوتاه است"})
            continue
        eos_a = getattr(lm_a.tokenizer, "eos_token_id", None)
        eos_b = getattr(lm_b.tokenizer, "eos_token_id", None)
        ya = greedy_continuation(lm_a.model, ids_a, p.m, eos_a)
        yb = greedy_continuation(lm_b.model, ids_b, p.m, eos_b)
        if min(ya.numel(), yb.numel()) < p.min_m_eff:
            rows.append({"index": i, "skipped_reason": "ادامهٔ مرجع کوتاه است"})
            continue
        ma = compute_importance(lm_a.model, ids_a, ya, cfg_a).importance.numpy()
        mb = compute_importance(lm_b.model, ids_b, yb, cfg_a).importance.numpy()
        rho = spearman(ma, mb)
        jac = _top_jaccard(ma, mb, p.sink, p.frac)
        rows.append({"index": i, "n_tokens": int(ids_a.numel()), "rho": rho, "jaccard": jac})
        if rho is not None:
            rhos.append(rho)
        if jac is not None:
            jacs.append(jac)
        ctx.progress(i + 1, len(p.items), f"آیتم {i + 1} از {len(p.items)}")
    return {"items": rows, "rho_mean": float(np.mean(rhos)) if rhos else None,
            "jaccard_mean": float(np.mean(jacs)) if jacs else None,
            "n_compared": len(rhos), "warnings": lm_a.warnings + lm_b.warnings,
            "limitations": [BF16_NOTE,
                            {"key": "same_tokenizer", "text": "مقایسه فقط با tokenization یکسان معتبر است (ردِ صریح در غیر این صورت)."}],
            "fingerprint": {"models": p.model_ids, "semantics": p.semantics, "code_version": ctx.code_version}}


def _attention_signal(model, ids):
    """(N,) accumulated prefill attention received, averaged over layers/heads/queries.
    Forced to the eager kernel: sdpa/flash return no usable attention weights (NaN)."""
    import torch
    prev = getattr(model.config, "_attn_implementation", None)
    try:
        model.set_attn_implementation("eager")
    except Exception:  # noqa: BLE001 - older API
        model.config._attn_implementation = "eager"
    try:
        with torch.inference_mode():
            out = model(input_ids=ids[None], output_attentions=True, use_cache=False)
    finally:
        if prev:
            try:
                model.set_attn_implementation(prev)
            except Exception:  # noqa: BLE001
                model.config._attn_implementation = prev
    n = ids.numel()
    acc = torch.zeros(n, dtype=torch.float64)
    for a in out.attentions:                       # (1, H, L, L)
        if a is None:
            continue
        t = a[0].double().sum(dim=0).sum(dim=0)    # sum over heads and query rows -> column sums
        acc[: min(n, t.numel())] += t[:n] if t.numel() >= n else torch.cat([t, torch.zeros(n - t.numel(), dtype=torch.float64)])
    k = sum(1 for a in out.attentions if a is not None) or 1
    return (acc / k).numpy()


def run_bench(ctx, raw: dict) -> dict:
    from ..domain.oracle import OracleConfig, compute_importance, mean_nll
    p = BenchParams(**raw)
    lm = ctx.models.get(p.model_id)
    ids_by_method = p.methods or list(REGISTRY)
    unknown = [m for m in ids_by_method if m not in REGISTRY]
    if unknown:
        raise ValueError(f"روش‌های ثبت‌نشده: {', '.join(unknown)}")
    specs = [REGISTRY[m] for m in ids_by_method]
    cfg = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
    per_method: dict[str, dict[str, list[float]]] = {s.id: {"rho": [], "tau": [], "jac": [], "rec": [], "dnll": []}
                                                     for s in specs}
    rows = []
    for i, text in enumerate(p.items):
        if ctx.should_cancel():
            raise Cancelled()
        try:
            ids, _ = prepare_prompt(lm.tokenizer, text, p.max_tokens, True)
            if ids.numel() <= p.sink + 1:
                raise SkipItem("prompt خیلی کوتاه است")
            y = _reference(lm, ids, p)
            imp = compute_importance(lm.model, ids, y, cfg).importance.numpy()
            cand = candidate_indices(imp, p.sink)
            k = min(budget_k(len(cand), p.frac), len(cand))
            oracle_top = set(map(int, top_indices(imp, k, cand)))
            signals = {"n": int(ids.numel()), "pos": np.arange(ids.numel(), dtype=float),
                       "attn": _attention_signal(lm.model, ids)}
            base = mean_nll(lm.model, ids, y, [], p.semantics)
            row: dict[str, Any] = {"index": i, "n_tokens": int(ids.numel()), "k": k, "methods": {}}
            for spec in specs:
                keep = keep_for(spec, signals, p.sink, p.frac, p.seed + i)
                keep_set = set(range(ids.numel())) if keep is None else set(map(int, keep))
                removed = [j for j in range(ids.numel()) if j not in keep_set]
                m_rho = spearman(signals["attn"], imp) if spec.id == "h2o_prefill" else \
                    (spearman(signals["pos"], imp) if spec.id in ("last_k", "first_k") else None)
                m_tau = kendall(signals["attn"], imp) if spec.id == "h2o_prefill" else None
                jac = None if keep is None else jaccard(sorted(keep_set), sorted(oracle_top))
                rec = recall_at_k(sorted(oracle_top), sorted(keep_set))
                dnll = (None if len(removed) >= ids.numel()        # degenerate: nothing of P remains
                        else mean_nll(lm.model, ids, y, removed, p.semantics) - base)
                row["methods"][spec.id] = {"rho": m_rho, "kendall": m_tau, "jaccard": jac,
                                           "recall_at_k": rec, "dnll": dnll}
                for key, val in (("rho", m_rho), ("tau", m_tau), ("jac", jac), ("rec", rec), ("dnll", dnll)):
                    if val is not None:
                        per_method[spec.id][key].append(val)
            rows.append(row)
        except SkipItem as e:
            rows.append({"index": i, "skipped_reason": str(e)})
        ctx.progress(i + 1, len(p.items), f"آیتم {i + 1} از {len(p.items)}")
    matrix = [dict({"method": s.id, "label": s.label, "kind": s.kind, "claim": s.claim},
                   **{key: (float(np.mean(vals)) if vals else None) for key, vals in per_method[s.id].items()})
              for s in specs]
    scored = [m for m in matrix if m["jac"] is not None]
    ranked = sorted(scored, key=lambda m: -m["jac"])
    for r, m in enumerate(ranked, 1):
        m["rank_by_jaccard"] = r
    return {"items": rows, "matrix": matrix, "ranking": [m["method"] for m in ranked],
            "warnings": lm.warnings,
            "limitations": [BF16_NOTE,
                            {"key": "proxy_methods", "text": "این نسخه روش‌های ثبت‌شدهٔ model-independent را داوری می‌کند؛ "
                                                             "روش‌های GPU-محور (snapkv، quest، …) پشت همان رابط ScoringMethod افزوده می‌شوند."},
                            {"key": "rho_scope", "text": "rho تنها برای روش‌هایی تعریف می‌شود که بردار نمره دارند؛ در غیر این صورت null است."}],
            "fingerprint": _fingerprint(ctx, p, lm)}


def _features(lm, ids, imp, base_lp_mean_nll):
    """Cheap per-token features (prompt-level split; no oracle leakage): pos, surprisal, lexical."""
    tok = lm.tokenizer
    n = ids.numel()
    texts = [tok.decode([int(t)]) for t in ids.tolist()]
    pos = np.arange(n) / max(n - 1, 1)
    digit = np.array([1.0 if (t.strip() and all(c.isdigit() for c in t.strip())) else 0.0 for t in texts])
    punct = np.array([1.0 if (t.strip() and all(not c.isalnum() for c in t.strip())) else 0.0 for t in texts])
    word_start = np.array([1.0 if t[:1].isspace() else 0.0 for t in texts])
    is_sink = (np.arange(n) < 4).astype(float)
    char_len = np.array([max(len(t), 1) / 10.0 for t in texts])
    return np.stack([pos, digit, punct, word_start, is_sink, char_len, np.full(n, base_lp_mean_nll)], axis=1)


def run_learned_train(ctx, raw: dict) -> dict:
    import torch
    from ..domain.oracle import OracleConfig, compute_importance, greedy_continuation, mean_nll
    p = LearnedTrainParams(**raw)
    lm = ctx.models.get(p.model_id)
    cfg = OracleConfig(p.semantics, p.sink, p.batch_size, p.kl_direction, p.min_m_eff)
    Xs, ys, item_of = [], [], []
    t_oracle = 0.0
    for i, text in enumerate(p.items):
        if ctx.should_cancel():
            raise Cancelled()
        try:
            ids, _ = prepare_prompt(lm.tokenizer, text, p.max_tokens, True)
            if ids.numel() <= p.sink + 1:
                continue
            eos = getattr(lm.tokenizer, "eos_token_id", None)
            y = greedy_continuation(lm.model, ids, p.m, eos)
            if y.numel() < p.min_m_eff:
                continue
            t0 = time.time()
            imp = compute_importance(lm.model, ids, y, cfg).importance.numpy()
            t_oracle += time.time() - t0
            base = mean_nll(lm.model, ids, y, [], p.semantics)
            feat = _features(lm, ids, imp, base)
            for j in range(ids.numel()):
                if np.isfinite(imp[j]):
                    Xs.append(feat[j]); ys.append(imp[j]); item_of.append(i)
        except Exception:  # noqa: BLE001 — skip bad items, never fail the job
            continue
        ctx.progress(i + 1, len(p.items), f"آیتم {i + 1} از {len(p.items)}")
    if not Xs:
        raise ValueError("هیچ آیتم معتبری برای آموزش نبود")
    X = np.asarray(Xs); yv = np.log1p(np.asarray(ys))     # log1p target: heavy-tailed scores
    items = np.asarray(item_of)
    uniq = np.unique(items)
    if len(uniq) < 4:
        raise ValueError("برای split سه‌گانه حداقل ۴ آیتم لازم است")
    rng = np.random.RandomState(p.seed)
    perm = rng.permutation(uniq)
    n_tr = max(2, int(round(0.7 * len(perm))))
    n_va = max(1, int(round(0.15 * len(perm))))
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    mask_tr = np.isin(items, tr); mask_va = np.isin(items, va); mask_te = np.isin(items, te)
    mu, sd = X[mask_tr].mean(0), X[mask_tr].std(0) + 1e-8
    Xn = (X - mu) / sd
    Xtr, ytr = torch.tensor(Xn[mask_tr], dtype=torch.float32), torch.tensor(yv[mask_tr], dtype=torch.float32)
    Xva, yva = torch.tensor(Xn[mask_va], dtype=torch.float32), torch.tensor(yv[mask_va], dtype=torch.float32)
    Xte, yte = torch.tensor(Xn[mask_te], dtype=torch.float32), torch.tensor(yv[mask_te], dtype=torch.float32)
    yte_np = np.expm1(yte.numpy()); yte_idx = items[mask_te]

    reports = []
    for arch in p.models:
        t0 = time.time()
        if arch == "linear":
            net = torch.nn.Linear(Xtr.shape[1], 1)
        else:
            net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 64), torch.nn.ReLU(),
                                      torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        lossf = torch.nn.MSELoss()
        for _ in range(p.epochs):
            opt.zero_grad(); lossf(net(Xtr).squeeze(-1), ytr).backward(); opt.step()
        train_s = time.time() - t0
        with torch.no_grad():
            pred = torch.expm1(net(Xte).squeeze(-1)).numpy()
        rhos, errs = [], []
        for it in np.unique(yte_idx):
            m = yte_idx == it
            if m.sum() >= 3:
                r = spearman(pred[m], yte_np[m])
                if r is not None:
                    rhos.append(r)
        t_pred = time.time() - t0 - train_s
        reports.append({"arch": arch, "rho_holdout_mean": float(np.mean(rhos)) if rhos else None,
                        "n_holdout_items": int(len(np.unique(yte_idx))),
                        "train_seconds": round(train_s, 3),
                        "speedup_vs_oracle": round(t_oracle / max(t_pred + 1e-9, 1e-9), 1)})
    return {"n_tokens_trained": int(mask_tr.sum()), "n_tokens_holdout": int(mask_te.sum()),
            "split_items": {"train": len(tr), "val": len(va), "holdout": len(te)},
            "oracle_seconds": round(t_oracle, 2), "models": reports,
            "warnings": lm.warnings,
            "limitations": [BF16_NOTE,
                            {"key": "surrogate_features",
                             "text": "ویژگی‌های این نسخه سبک‌اند (position/واژگانی/surprisal)؛ ویژگی‌های attention-محور در گام بعد افزوده می‌شوند."}],
            "fingerprint": _fingerprint(ctx, p, lm)}
