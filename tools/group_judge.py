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
    Canberra." + the E3 question) plus two suite controls:
      V(S) = KL between the reference next-token distributions and the same run with the
             whole set S masked out at once (positions preserved, protocol of run_evict);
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
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MATRIX = ROOT / "results" / "experiments_full_20261120" / "matrix" / "result.json"
E3_FILE = ROOT / "results" / "ac35a1d1c68d.json"   # flow_compare, gemma-3-4b-pt, N=99, E3 text
OUT_STORED = ROOT / "results" / "group_judge_stored.json"
OUT_GPU = ROOT / "results" / "group_judge_gpu.json"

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
    import torch
    from scipy.stats import rankdata

    from experiments import collect, common
    from app.oracle import divergence_rows, fwd

    from experiments.stats_core import SINK, bootstrap_ci, spearman

    model, tok = collect.load_model("google/gemma-3-4b-pt")
    dev = torch.device("cuda")

    prompts = [{"id": f"e3_k{k}", "text": e3_prompt(k), "needle": k >= 1} for k in (12, 6, 3, 1)]
    try:
        suite = collect.select_prompts(2, 42)
        prompts += [{"id": f"suite_{s['id']}", "text": s["text"], "needle": False} for s in suite]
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
                """V(S): mean KL over horizon rows when each token set is masked at once."""
                out = []
                bt, bb = collect.batch_cfg(scale)
                bs = max(1, min(bb, bt // max(L, 1)))
                with torch.no_grad():
                    ones = torch.ones(1, L, dtype=torch.long, device=dev)
                    ref = fwd(model, keep=m + 1, input_ids=S, position_ids=pos,
                              attention_mask=ones, **{"use_cache": False}).logits[:, :m]
                    p_ref = torch.log_softmax(ref[0].float(), -1).exp()
                    for b0 in range(0, len(subsets), bs):
                        chunk = subsets[b0:b0 + bs]
                        masks = torch.ones(len(chunk), L, dtype=torch.long, device=dev)
                        for j, sub in enumerate(chunk):
                            masks[j, list(sub)] = 0
                        lp = torch.log_softmax(
                            fwd(model, keep=m + 1, input_ids=S.expand(len(chunk), -1),
                                position_ids=pos.expand(len(chunk), -1), attention_mask=masks,
                                **{"use_cache": False}).logits[:, :m].float(), -1)
                        d = divergence_rows(p_ref, lp).cpu().numpy()
                        d[:, m_eff:] = 0.0
                        out.extend(d.mean(1).tolist())
                return np.asarray(out, float)

            rng = random.Random(7)
            toks = [i for i in range(SINK, N)]                     # judge domain (sink kept)
            singles = v([[i] for i in toks])                       # imp1 under same protocol
            imp1 = {i: float(x) for i, x in zip(toks, singles)}

            row: dict = {"id": pr["id"], "N": N, "m_eff": m_eff}
            if pr["needle"]:
                canb = tok("Canberra", add_special_tokens=False).input_ids[0]
                B = [i for i in toks if int(ids[0, i]) == canb or tok.decode(ids[0, i]).strip() == "Canberra"]
                row["needle_tokens"] = len(B)
                vB = float(v([B])[0])
                sumB = sum(imp1[i] for i in B)
                row["V_block"], row["sum_single_block"] = vB, sumB
                row["additivity_ratio_block"] = vB / max(sumB, EPS)
                ctl = rng.sample([i for i in toks if i not in B], len(B))
                vC = float(v([ctl])[0])
                sumC = sum(imp1[i] for i in ctl)
                row["additivity_ratio_random"] = vC / max(sumC, EPS)
                row["imp1_rank_needle_mean"] = float(np.mean([rankdata(-singles)[toks.index(i)] for i in B]))
                # ---- Monte-Carlo Shapley (64 permutations, all tokens, no truncation)
                M = 64
                perms = [rng.sample(toks, len(toks)) for _ in range(M)]
                phi = {i: 0.0 for i in toks}
                for j in range(len(toks)):
                    coal = [set(p[: j + 1]) for p in perms]
                    prev = [set(p[:j]) for p in perms]
                    vv = v([sorted(c) for c in coal])
                    vp = v([sorted(c) for c in prev]) if j else np.zeros(M)
                    marg = vv - vp
                    for p, mg in zip(perms, marg):
                        phi[p[j]] += float(mg) / M
                phis = np.asarray([phi[i] for i in toks], float)
                row["rho_imp1_vs_shapley"] = spearman(np.asarray([imp1[i] for i in toks]), phis)
                row["shapley_rank_needle_mean"] = float(np.mean([rankdata(-phis)[toks.index(i)] for i in B]))
                # ---- method proxies vs each judge
                pos_score = np.asarray([-i for i in toks], float)
                try:
                    from app.policies import attention_h2o_importance
                    h2o = np.asarray(attention_h2o_importance(model, ids), float)[SINK:N]
                except Exception:  # noqa: BLE001
                    h2o = None
            else:
                pos_score = np.asarray([-i for i in toks], float)
                h2o = None
            imp1_v = np.asarray([imp1[i] for i in toks], float)
            row["rho_recency_vs_imp1"] = spearman(pos_score, imp1_v)
            if pr["needle"]:
                row["rho_recency_vs_shapley"] = spearman(pos_score, phis)
            if h2o is not None:
                row["rho_h2o_vs_imp1"] = spearman(h2o, imp1_v)
                if pr["needle"]:
                    row["rho_h2o_vs_shapley"] = spearman(h2o, phis)
            return row

        try:
            row = common.with_oom_retry(one)
        except Exception as exc:  # noqa: BLE001
            row = {"id": pr["id"], "error": f"{type(exc).__name__}: {exc}"}
            print(f"[{pr['id']}] FAILED {row['error']}")
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    ok = [r for r in results if "error" not in r]
    out = {"prompts": results,
           "summary": {
               "additivity_ratio_block": bootstrap_ci([r["additivity_ratio_block"] for r in ok
                                                       if "additivity_ratio_block" in r], B=2000, seed=0),
               "additivity_ratio_random": bootstrap_ci([r["additivity_ratio_random"] for r in ok
                                                        if "additivity_ratio_random" in r], B=2000, seed=0),
               "rho_imp1_vs_shapley": bootstrap_ci([r["rho_imp1_vs_shapley"] for r in ok
                                                    if "rho_imp1_vs_shapley" in r], B=2000, seed=0),
           }}
    OUT_GPU.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_GPU.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(stored() if (len(sys.argv) > 1 and sys.argv[1] == "stored") else gpu())
