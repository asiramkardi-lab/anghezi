#!/usr/bin/env python3
"""بازآموزی مدل‌های عصبی جانشین روی سوئیتِ اصلاح‌شدهٔ ۵۶متنی (بازبین ۲۴ نوامبر، نسخهٔ 4.3).

ایراد (پیوست الف، بندهای ۲۳/۳۱/۳۲ و جدول 7.4): سطرهای mlp/gru/transformer از
`card.json` قدیمی (مجموعهٔ ۴۰متنی، ترازِ نشانه‌های جایگاهِ پیش از اصلاح) بودند و
در کنارِ اعدادِ بازمحاسبه‌شده از دادهٔ اصلاح‌شده چسبانده شده بودند.

این ابزار همان پروتکل `tools/paired_surrogate_test.py` را برای شبکه‌های عصبی اجرا
می‌کند: دادهٔ `backend/artifacts/learned/datasets/03bec3175f` (۵۶ پرسش، لایبلِ
آفلاینِ اصلاح‌شده)، هدف log1p(imp/median)، استانداردسازی ویژگی روی دادهٔ آموزش،
رگرسیونِ LOO (هر پرسش یک بار بیرون)، ρِ اسپیرمنِ پرسش‌محور بدونِ توکن‌های sink،
مقایسهٔ جفتیِ ویلکاکسون با «آخرِ متن» و اصلاحِ هلم روی سه مقایسه.

خروجی: results/surrogate_neural_refit.json  (سطرهای تازهٔ جدول 7.4)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.stats_core import SINK, bootstrap_ci, budget_k, jaccard, nanmean, spearman, top_set  # noqa: E402
from experiments.surrogate_analysis import load_dataset  # noqa: E402

DS_ID = sys.argv[1] if len(sys.argv) > 1 else "03bec3175f"
FRAC = 0.2
SEED = 0
EPOCHS_MLP, EPOCHS_SEQ = 20, 15
LR, HID = 3e-3, 48
BATCH_MLP, BATCH_SEQ = 512, 8
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)


def per_prompt_metrics(preds, Y):
    """دقیقاً همان متریکِ `surrogate_analysis.analyze_dataset`: اسپیرمن روی توکن‌های غیر sink،
    بازیافت و ژاکارد روی K = ۲۰٪ بودجه، تا سطرهایِ تازه با سطرهایِ رسمیِ جدول یکسان بسنجند."""
    out = []
    for i in range(len(Y)):
        K = budget_k(len(Y[i]), FRAC)
        out.append((spearman(preds[i][SINK:], Y[i][SINK:]),
                    len(top_set(preds[i], K) & top_set(Y[i], K)) / K,
                    jaccard(top_set(preds[i], K), top_set(Y[i], K))))
    return out


def make_net(kind, F):
    """همهٔ مدل‌ها یک وجه دارند: ورودی [B,T,F] و ماسکِ پدِ [B,T]، خروجی [B,T].
    MLP نقطه‌ای است (توکن‌ها را آمیخته نمی‌کند)؛ GRU و ترنسفورمر توالی‌محورند."""
    if kind == "mlp":
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(F, HID), nn.ReLU(),
                                         nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))

            def forward(self, x, pad=None):
                B, T, _ = x.shape
                return self.net(x.reshape(B * T, -1)).reshape(B, T)
        return M()
    if kind == "gru":
        class G(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(F, HID)
                self.g = nn.GRU(HID, HID, batch_first=True)
                self.o = nn.Linear(HID, 1)

            def forward(self, x, pad=None):
                h, _ = self.g(self.inp(x))
                return self.o(h).squeeze(-1)
        return G()

    class T(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(F, HID)
            self.enc = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(HID, nhead=4, dim_feedforward=HID * 2, batch_first=True,
                                           activation="relu", dropout=0.0), num_layers=1)
            self.o = nn.Linear(HID, 1)

        def forward(self, x, pad=None):
            return self.o(self.enc(self.inp(x), src_key_padding_mask=pad)).squeeze(-1)
    return T()


def _pad(seqs, Ts, targets):
    """چند پرسهٔ [T_i,F] را به [B,Tmax,F] می‌رساند؛ جای پدها صفر است و ماسکِ پد برمی‌گردد."""
    B, F = len(seqs), seqs[0].shape[1]
    Tmax = max(Ts)
    Xb = np.zeros((B, Tmax, F), dtype=np.float32)
    Pb = np.ones((B, Tmax), dtype=bool)
    Yb = np.zeros((B, Tmax), dtype=np.float32)
    for j, (s, t, y) in enumerate(zip(seqs, Ts, targets)):
        Xb[j, :t] = s[:t]
        Pb[j, :t] = False
        Yb[j, :t] = y[:t]
    return (torch.tensor(Xb), torch.tensor(Pb), torch.tensor(Yb))


def fit_predict(kind, Xtr, ytr, Xte):
    """Xtr: فهرستِ ردیف‌های [T_i,F] آموزش (استانداردسازی‌شده)؛ ytr هدفِ همان ردیف‌ها؛
    Xte: یک ردیف [T,F] تست. خروجی: بردارِ پیش‌بینی به طول T."""
    torch.manual_seed(SEED)
    net = make_net(kind, Xtr[0].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    Ts = [len(x) for x in Xtr]
    ep = EPOCHS_MLP if kind == "mlp" else EPOCHS_SEQ
    net.train()
    for _ in range(ep):
        order = np.argsort(rng.permutation(len(Xtr)))
        if kind == "mlp":
            rows = np.concatenate([Xtr[i] for i in order], 0)
            ys = np.concatenate([ytr[i] for i in order], 0)
            for i in range(0, len(rows), BATCH_MLP):
                xb = torch.tensor(rows[i:i + BATCH_MLP], dtype=torch.float32).unsqueeze(0)
                yb = torch.tensor(ys[i:i + BATCH_MLP], dtype=torch.float32).unsqueeze(0)
                opt.zero_grad()
                loss = ((net(xb) - yb) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
        else:
            perm = rng.permutation(len(Xtr))
            for i in range(0, len(perm), BATCH_SEQ):
                sel = perm[i:i + BATCH_SEQ]
                if len(sel) < 2:
                    continue
                Xb, Pb, Yb = _pad([Xtr[j] for j in sel], [Ts[j] for j in sel], [ytr[j] for j in sel])
                keep = (~Pb).float()
                opt.zero_grad()
                loss = (((net(Xb, Pb) - Yb) ** 2) * keep).sum() / keep.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
    net.eval()
    with torch.no_grad():
        x = torch.tensor(Xte, dtype=torch.float32).unsqueeze(0)
        return net(x, torch.zeros(1, x.shape[1], dtype=torch.bool))[0].numpy()


def loo(kind, X, Y, Tt):
    """leave-one-prompt-out: هر پرسش یک بار بیرونِ آموزش؛ استانداردسازی فقط با آمارِ آموزش."""
    import time
    n = len(X)
    preds, t0 = [], time.time()
    for k in range(n):
        tr = [i for i in range(n) if i != k]
        pooled = np.concatenate([X[i] for i in tr], 0)
        mu, sd = pooled.mean(0), pooled.std(0) + 1e-9
        p = fit_predict(kind, [(X[i] - mu) / sd for i in tr], [Tt[i] for i in tr], (X[k] - mu) / sd)
        preds.append(p[: len(X[k])])
        if (k + 1) % 8 == 0:
            print(f"  {kind} loo {k + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return preds


def main() -> int:
    ds_dir = ROOT / "backend" / "artifacts" / "learned" / "datasets" / DS_ID
    X, Y, cats, featnames, _ = load_dataset(ds_dir)
    n = len(X)
    med = float(np.median(np.concatenate(Y)[np.concatenate(Y) > 0]))
    Tt = [np.log1p(np.clip(y, 0, None) / med) for y in Y]
    pos = [np.arange(len(y), dtype=float) for y in Y]
    m_rec = per_prompt_metrics(pos, Y)
    rho_rec = [a for a, _, _ in m_rec]
    ci_rec = bootstrap_ci(rho_rec)

    out = {"dataset_id": DS_ID, "n_prompts": n, "n_features": len(featnames), "frac": FRAC,
           "protocol": ("LOO پرسش‌محور؛ هدف log1p(imp/median)؛ استانداردسازی داخلِ آموزش؛ "
                        "متریک‌ها همان `surrogate_analysis.analyze_dataset` (اسپیرمن روی توکن‌های غیر sink، "
                        "بازیافت/ژاکارد روی K=۲۰٪)؛ بازهٔ بوت‌استرپ با `stats_core.bootstrap_ci`؛ "
                        "ویلکاکسون جفتی در برابر recency؛ هلم روی ۳ مقایسه"),
           "nets": {"mlp": "۲ لایهٔ پنهان، پهنا ۴۸، ReLU، نقطه‌ای",
                    "gru": "GRU دوجهته، پهنا ۴۸، ورودیِ خطی",
                    "transformer": "یک لایهٔ encoder، ۴ سر، پهنا ۴۸، بدون dropout"},
           "recency": {"spearman": {k: round(v, 3) for k, v in ci_rec.items()},
                       "recall_at_k": round(float(nanmean([b for _, b, _ in m_rec])), 3),
                       "jaccard": round(float(nanmean([c for _, _, c in m_rec])), 3)},
           "models": {}}
    ps = {}
    for kind in ("mlp", "gru", "transformer"):
        m = per_prompt_metrics(loo(kind, X, Y, Tt), Y)
        r = [a for a, _, _ in m]
        ci = bootstrap_ci(r)
        d = np.array(r) - np.array(rho_rec)
        try:
            p = float(wilcoxon(d, alternative="greater").pvalue)
        except ValueError:
            p = 1.0
        ps[kind] = p
        out["models"][kind] = {"spearman": {k: round(v, 3) for k, v in ci.items()},
                               "recall_at_k": round(float(nanmean([b for _, b, _ in m])), 3),
                               "jaccard": round(float(nanmean([c for _, _, c in m])), 3),
                               "mean_diff_vs_recency": round(float(np.mean(d)), 3),
                               "p_wilcoxon_gt": round(p, 4),
                               "rho_per_prompt": [round(float(v), 4) for v in r]}
        print(kind, out["models"][kind]["spearman"], out["models"][kind]["recall_at_k"], flush=True)
    # هلم روی سه p
    ks = sorted(ps, key=lambda k: ps[k])
    run = 0.0
    for rank, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - rank) * ps[k]))
        out["models"][k]["p_holm"] = round(run, 4)
        out["models"][k]["beats_recency_holm_005"] = run < 0.05
    (ROOT / "results" / "surrogate_neural_refit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote results/surrogate_neural_refit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
