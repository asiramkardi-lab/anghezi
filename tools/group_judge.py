"""Group-judge experiment: quantify the single-member bias of the Future-KL judge.

Reviewer item (24 Nov 2026): imp(t_i) measures removing ONE token, but methods evict 80%
of the prompt at once. With repeated information each single removal costs ~0 while
removing ALL copies is catastrophic - so a redundancy-targeting method (mmr_greedy) can
be punished (rho = -0.630 on E3) by the judge itself.

Two modes:

  stored  (CPU, stored data only)
    From the full-run matrix: rank the 25 methods by judge-correlation and by actual
    damage (delta_nll); report the rank shift - how much of a method's "distance to the
    judge" is reproduced in downstream damage and how much is judge-internal.

  gpu     (queued after the reviewer1 chain; RTX 4090)
    On E3-style repeated-needle prompts (12/6/3/1 copies of "The capital of Australia is
    Canberra." + the E3 question) plus suite controls:
      V(S) = KL between the reference next-token distributions and the same run with every
             token of S DELETED at once (survivors keep their position ids -- the official
             `run_remove` intervention; X6 shows attention-masking is a different
             intervention: rho(imp,pos) 0.951 under remove vs 0.221 under evict);
      (a) single importance imp1(i) = V({i}) under the same protocol;
      (b) additivity ratio R(B) = V(B) / sum_i imp1(i) for the needle block B and for a
          random control set of equal size;
      (c) Monte-Carlo Shapley values phi_i (64 permutations, all tokens, no truncation at
          N ~ 100); agreement rho(imp1, phi) and the rank that the needle copies get
          under imp1 vs phi;
      (d) agreement of two method scores (recency, h2o) with imp1 vs with phi - if h2o's
          penalty shrinks under the group judge, part of the distance was single-member.

Run:  backend/.venv/bin/python tools/group_judge.py stored
      backend/.venv/bin/python tools/group_judge.py gpu
Out:  results/group_judge_stored.json · results/group_judge_gpu.json
      (FUTUREKL_GROUPJUDGE_OUT overrides the gpu-mode output path)
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))   # app.oracle lives in the backend package

MATRIX = ROOT / "results" / "experiments_full_20261120" / "matrix" / "result.json"
E3_FILE = ROOT / "results" / "ac35a1d1c68d.json"   # flow_compare, gemma-3-4b-pt, N=99, E3 text
OUT_STORED = ROOT / "results" / "group_judge_stored.json"
# اجرایِ نخست (۲۵ نوامبر) با ماسکِ توجه (evict) بود و به‌همین‌دلیل با بقیهٔ رساله یک‌دست
# نیست؛ آن فایل نگه داشته می‌شود و اجرایِ درست‌شده (حذفِ واقعی = run_remove) اینجا نوشته می‌شود.
OUT_GPU = Path(os.environ.get("FUTUREKL_GROUPJUDGE_OUT",
                              str(ROOT / "results" / "group_judge_gpu_remove.json")))

E3_Q = "Question: What is the capital of Australia? Answer with one word."
EPS = 1e-9


# ------------------------------------------------------------------ stored (CPU)
def rank_of(values: dict[str, float], reverse: bool) -> dict[str, float]:
    order = sorted(values, key=lambda k: values[k], reverse=reverse)
    return {k: i + 1 for i, k in enumerate(order)}


def e3_stored(spearman) -> dict:
    """E3 is stored per-token: the judge's single-member imp AND every method's own scores.
    This measures the single-member penalty directly on the redundant text."""
    from scipy.stats import rankdata

    d = json.loads(E3_FILE.read_text(encoding="utf-8"))["result"]
    meth = {m["method"]: m for m in d["methods"] if m.get("has_scores") and isinstance(m.get("imp"), list)}
    judge = meth.get("future_kl")
    if not judge:
        return {"error": "future_kl imp not stored"}
    ji = judge["imp"]
    needle = [t["i"] for t in d["tokens"] if "Canberra" in t.get("text", "")]
    rj = rankdata(ji)                      # 1 = lowest importance
    pct = [float(rj[i]) / len(ji) for i in needle]
    k = max(1, int(round(d["frac"] * (d["N"] - 4))))
    top_j = set(sorted(range(4, d["N"]), key=lambda i: -ji[i])[:k])
    row = {"file": E3_FILE.name, "N": d["N"], "n_needle_tokens": len(needle), "budget_k": k,
           "needle_imp_percentile_mean": round(float(np.mean(pct)), 3),
           "judge_kept_needles": sum(1 for i in needle if i in top_j),
           "rho_vs_judge": {m: round(spearman(v["imp"], ji), 3) for m, v in sorted(meth.items()) if m != "future_kl"},
           "needle_kept_by": {}}
    counts = {m: sum(1 for t in d["tokens"] if "Canberra" in t.get("text", "") and m in t.get("keep_by", []))
              for m in meth}
    row["needle_kept_by"] = {m: c for m, c in sorted(counts.items(), key=lambda kv: -kv[1])[:8]}
    row["methods_worst_rho"] = sorted(row["rho_vs_judge"].items(), key=lambda kv: kv[1])[:5]
    return row


def stored() -> int:
    from experiments.stats_core import spearman

    res = json.loads(MATRIX.read_text(encoding="utf-8"))["result"]["per_model"]
    out = {}
    for model, pm in res.items():
        meth = pm["methods"]
        rho = {m: d["spearman"]["mean"] for m, d in meth.items()
               if isinstance(d.get("spearman"), dict) and d["spearman"]["mean"] is not None}
        dmg = {m: d["delta_nll"]["mean"] for m, d in meth.items()
               if isinstance(d.get("delta_nll"), dict) and d["delta_nll"]["mean"] is not None}
        common_m = sorted(set(rho) & set(dmg))
        rho = {m: rho[m] for m in common_m}
        dmg = {m: dmg[m] for m in common_m}
        r_judge = rank_of(rho, reverse=True)          # rank 1 = closest to judge
        r_damage = rank_of(dmg, reverse=False)        # rank 1 = least damage
        n = len(common_m)
        rows = {m: {"rho_vs_judge": round(rho[m], 3), "delta_nll": round(dmg[m], 3),
                    "rank_judge": r_judge[m], "rank_damage": r_damage[m],
                    "shift": r_judge[m] - r_damage[m]} for m in common_m}
        out[model] = {
            "n_methods": n,
            "rho_method_rankings": round(spearman([rho[m] for m in common_m], [-dmg[m] for m in common_m]), 3),
            "highlight": {m: rows[m] for m in ("mmr_greedy", "h2o", "last_k", "random", "first_k", "streaming_llm")
                          if m in rows},
            "worst_judge_shifts": sorted(rows.items(), key=lambda kv: -abs(kv[1]["shift"]))[:6],
        }
    out["_e3_stored"] = e3_stored(spearman)
    OUT_STORED.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for model, o in out.items():
        if model.startswith("_"):
            continue
        print(f"{model}: rho(judge-rank, damage-rank) = {o['rho_method_rankings']} over {o['n_methods']} methods")
        for m, r in o["highlight"].items():
            print(f"   {m:15s} rho={r['rho_vs_judge']:+.3f} rank_judge={r['rank_judge']:2d} "
                  f"rank_damage={r['rank_damage']:2d} shift={r['shift']:+d}")
    e3 = out["_e3_stored"]
    print(f"E3 stored ({e3.get('file')}): needle tokens={e3.get('n_needle_tokens')} "
          f"needle imp-percentile={e3.get('needle_imp_percentile_mean')} "
          f"judge kept {e3.get('judge_kept_needles')}/{e3.get('n_needle_tokens')} needles "
          f"| rho mmr={e3.get('rho_vs_judge', {}).get('mmr_greedy')}")
    print(f"wrote {OUT_STORED.relative_to(ROOT)}")
    return 0


# ------------------------------------------------------------------ gpu
def e3_prompt(k: int) -> str:
    return "The capital of Australia is Canberra. " * k + E3_Q


def gpu() -> int:
    """Group-judge measurement on ~20 prompts (reviewer item 2).

    Per prompt, under the official reference protocol (mask = simultaneous DELETION, like
    `oracle.run_remove`; positions of the survivors preserved; mean KL over the horizon):
      * imp1(i)          single-token removal value;
      * V(B_recent), V(B_random) at budget k = 20% of the judge domain, compared with
        the sum of the singles -> additivity ratio (how wrong the single-member view is
        for the sets the methods actually evict);
      * Monte-Carlo Shapley: full 64 permutations on the short E3 prompts, truncated
        (16 permutations x first 32 positions) on the long suite prompts;
      * rank agreement of imp1 with Shapley, recency (-i) and h2o scores.
    """
    import torch

    from experiments import collect, common
    from app.oracle import divergence_rows, fwd

    from experiments.stats_core import SINK, bootstrap_ci, spearman

    model, tok = collect.load_model("google/gemma-3-4b-pt")
    dev = torch.device("cuda")

    prompts = [{"id": f"e3_k{k}", "text": e3_prompt(k), "needle": k >= 1, "shap": "full"} for k in (12, 6, 3, 1)]
    try:
        suite = collect.select_prompts(16, 42)
        prompts += [{"id": f"suite_{s['id']}", "text": s["text"], "needle": False,
                     "shap": "sub" if i < 4 else ""} for i, s in enumerate(suite)]
    except Exception as exc:  # noqa: BLE001
        print(f"suite prompts unavailable: {exc}")

    results = []
    for pr in prompts:
        item = {"id": pr["id"], "text": pr["text"], "gold": "Canberra" if pr["needle"] else ""}

        def one(scale):
            p = collect.prepare(model, tok, item, 1024, 24, "left")
            ids, y, m, m_eff, N = p["ids"], p["y"], p["m"], p["m_eff"], p["N"]
            S = torch.cat([ids, y], 1)
            L = S.shape[1]
            pos = torch.arange(L, device=dev)[None]

            def v(subsets):
                """V(S): میانگین KL روی ردیف‌های افق، وقتی همهٔ توکن‌های S یک‌باره **حذف** می‌شوند
                (جایگاهِ بازمانده‌ها دست‌نخورده). یعنی همان مداخلهٔ رسمی `run_remove`؛
                نه ماسکِ توجه (X6 نشان می‌دهد این دو با هم تفاوت‌اند: ρِ remove با جایگاه
                0.951 ولی ρِ evict با جایگاه 0.221)."""
                out: list = [None] * len(subsets)
                bt, bb = collect.batch_cfg(scale)
                with torch.no_grad():
                    ref = fwd(model, keep=m + 1, input_ids=S, position_ids=pos,
                              **{"use_cache": False}).logits[:, :m]
                    p_ref = torch.log_softmax(ref[0].float(), -1).exp()
                    by_len: dict = {}
                    for j, sub in enumerate(subsets):
                        by_len.setdefault(len(sub), []).append(j)
                    for ln, js in sorted(by_len.items()):
                        bs = max(1, min(bb, bt // max(L - ln, 1)))
                        keep_all = torch.ones(L, dtype=torch.bool, device=dev)
                        seqs, poss = [], []
                        for j in js:
                            km = keep_all.clone()
                            km[list(subsets[j])] = False
                            seqs.append(S[0][km])
                            poss.append(pos[0][km])
                        for b0 in range(0, len(js), bs):
                            sel = list(range(b0, min(b0 + bs, len(js))))
                            lp = torch.log_softmax(
                                fwd(model, keep=m + 1, input_ids=torch.stack([seqs[i] for i in sel]),
                                    position_ids=torch.stack([poss[i] for i in sel]),
                                    **{"use_cache": False}).logits[:, :m].float(), -1)
                            d = divergence_rows(p_ref, lp).cpu().numpy()
                            d[:, m_eff:] = 0.0
                            for i, j in enumerate(sel):
                                out[j] = float(d[i].mean())
                if any(o is None for o in out):        # grouping/indexing bug must never pass silently
                    raise RuntimeError(f"V(S) left {sum(o is None for o in out)} of {len(out)} subsets uncomputed")
                return np.asarray(out, float)

            rng = random.Random(7)
            toks = [i for i in range(SINK, N)]                     # judge domain (sink kept)
            singles = v([[i] for i in toks])                       # imp1 under same protocol
            imp1 = {i: float(x) for i, x in zip(toks, singles)}
            imp1_v = np.asarray([imp1[i] for i in toks], float)
            pos_score = np.asarray([float(i) for i in toks])   # recency = جایگاه (بزرگ‌تر = تازه‌تر)

            row: dict = {"id": pr["id"], "N": N, "m_eff": m_eff}

            # --- budget-size block removal: recent block and random block
            k = max(2, round(0.2 * len(toks)))
            b_rec = toks[-k:]
            b_rnd = rng.sample(toks, k)
            v_rec = float(v([b_rec])[0]); v_rnd = float(v([b_rnd])[0])
            s_rec = sum(imp1[i] for i in b_rec); s_rnd = sum(imp1[i] for i in b_rnd)
            row.update(budget_k=k, V_recent=v_rec, sum_single_recent=s_rec,
                       additivity_ratio_recent=v_rec / max(s_rec, EPS),
                       V_random=v_rnd, sum_single_random=s_rnd,
                       additivity_ratio_random=v_rnd / max(s_rnd, EPS))

            # --- needle block (E3 only): the 12 redundant copies as one set
            if pr["needle"]:
                canb = tok("Canberra", add_special_tokens=False).input_ids[0]
                B = [i for i in toks if int(ids[0, i]) == canb or tok.decode(ids[0, i]).strip() == "Canberra"]
                row["needle_tokens"] = len(B)
                vB = float(v([B])[0]); sumB = sum(imp1[i] for i in B)
                row.update(V_block=vB, sum_single_block=sumB,
                           additivity_ratio_block=vB / max(sumB, EPS))

            # --- Monte-Carlo Shapley: full on E3; 32-player subsample on 4 long prompts
            mode = pr.get("shap") or ""
            if mode == "full":
                players, M = toks, 64
            elif mode == "sub":
                top = sorted(toks, key=lambda i: -imp1[i])[:16]
                rest = [i for i in toks if i not in set(top)]
                players = sorted(top + rng.sample(rest, min(16, len(rest))))
                M = 16
            else:
                players = []
            if players:
                pset = set(players)
                perms = [rng.sample(players, len(players)) for _ in range(M)]
                phi = {i: 0.0 for i in players}
                for j in range(len(players)):
                    coal = [sorted(p[: j + 1]) for p in perms]
                    vv = v(coal)
                    vp = v([sorted(p[:j]) for p in perms]) if j else np.zeros(M)
                    for p, mg in zip(perms, vv - vp):
                        phi[p[j]] += float(mg) / M
                pv = np.asarray([phi[i] for i in players], float)
                iv = np.asarray([imp1[i] for i in players], float)
                row["shapley_players"], row["shapley_permutations"], row["shapley_mode"] = len(players), M, mode
                row["rho_imp1_vs_shapley"] = spearman(iv, pv)
                row["rho_recency_vs_shapley"] = spearman(np.asarray([float(i) for i in players]), pv)
                row["_phi"] = {str(i): round(float(x), 6) for i, x in zip(players, pv)}

            from scipy.stats import rankdata
            row["rho_recency_vs_imp1"] = spearman(pos_score, imp1_v)
            try:
                from app.policies import attention_h2o_importance
                h2o = np.asarray(attention_h2o_importance(model, ids), float)[SINK:N]
            except Exception:  # noqa: BLE001
                h2o = None
            if h2o is not None and len(h2o) == len(toks):
                row["rho_h2o_vs_imp1"] = spearman(h2o, imp1_v)
            if pr["needle"]:
                B_i = [toks.index(i) for i in B]
                row["imp1_rank_needle_mean"] = float(np.mean(rankdata(-imp1_v)[B_i]))
                if mode == "full":
                    phis = np.asarray([row["_phi"][str(i)] for i in toks], float)
                    row["shapley_rank_needle_mean"] = float(np.mean(rankdata(-phis)[B_i]))
                    row["rho_h2o_vs_shapley"] = spearman(h2o, phis) if h2o is not None and len(h2o) == len(toks) else None
            return row

        try:
            row = common.with_oom_retry(one)
        except Exception as exc:  # noqa: BLE001
            row = {"id": pr["id"], "error": f"{type(exc).__name__}: {exc}"}
            print(f"[{pr['id']}] FAILED {row['error']}")
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, (list, dict))},
                         ensure_ascii=False), flush=True)

    ok = [r for r in results if "error" not in r]

    def col(key):
        return [r[key] for r in ok if key in r]

    out = {"prompts": results, "n_prompts": len(ok),
           "summary": {key: bootstrap_ci(col(key), B=2000, seed=0)
                       for key in ("additivity_ratio_recent", "additivity_ratio_random",
                                   "additivity_ratio_block", "rho_imp1_vs_shapley",
                                   "rho_recency_vs_imp1", "rho_recency_vs_shapley",
                                   "rho_h2o_vs_imp1", "rho_h2o_vs_shapley")}}
    OUT_GPU.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    print(f"wrote {OUT_GPU.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(stored() if (len(sys.argv) > 1 and sys.argv[1] == "stored") else gpu())
