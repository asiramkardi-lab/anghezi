# fk_scratch — clean-room Future-KL (remove-only)

This folder is a self-contained re-implementation of the thesis idea and all KV
policies, written in the style of the reference code in
`rasbt/LLMs-from-scratch` and `rasbt/reasoning-from-scratch`:

| module | reference code |
| --- | --- |
| `fk/kv_cache.py` | `LLMs-from-scratch/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py` (pre-allocated `cache_k`/`cache_v` per layer, shared write pointer, window shift, `reset`) |
| `fk/generation.py` | same file, `generate_text_simple_cached` (prefill + single-token cached decoding, EOS early stop, optional temperature sampling) |
| `fk/models_scratch.py` | `reasoning-from-scratch/chC/01_main-chapter-code/chC_main.ipynb` & `chD_main.ipynb` (Qwen3), `LLMs-from-scratch/ch05/11_qwen3`, `ch05/12_gemma3`, `ch04` (GPT-2) |
| `fk/oracle.py` | Future-KL definition (chapter 3): physical single-token **removal** with original RoPE positions; the only intervention used in every experiment |
| `fk/kv_methods/` | the 25 KV policies of the thesis (20 published algorithms + `full_kv`, `random`, `first_k`, `last_k`, `streaming_llm`, `mmr_greedy`); unchanged algorithm implementations |
| `fk/methods.py` | build real per-layer attention + post-RoPE Q/K from the clean-room models, run all policies, aggregate token ranking + keep set, evaluate with the remove-only protocol |
| `fk/experiments.py` | per-item runner: oracle, F3 sensitivity probes, X1 batch noise, X2 gap-vs-compact positions, X5 budget sensitivity, matrix + X8, X9 continuation stability |
| `fk/analyze.py` | aggregate per-item JSON into summaries/tables |

## Models verified against HuggingFace (exact logits / cache parity)

* `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`
* `google/gemma-3-270m`, `google/gemma-3-1b-pt`
  (max |logit diff| = 0.0 in bf16; cache vs no-cache greedy tokens identical; gap
  position ids identical)

## Correctness checks

```bash
# HF parity + gap positions + cache generation parity
python fk/parity_test.py Qwen/Qwen3-0.6B google/gemma-3-270m
# removal-only oracle vs independent slow loop (float32 exact / bf16 batch=1)
python fk/test_oracle.py Qwen/Qwen3-0.6B            # float32
python fk/test_oracle.py Qwen/Qwen3-0.6B --bf16     # bf16
# old HF removal oracle vs clean-room removal oracle
python fk/crosscheck_hf.py Qwen/Qwen3-0.6B
```

## Experiments (remove-only protocol)

```bash
python -m fk.experiments --model Qwen/Qwen3-0.6B --n-items 12 --seed 11 \
    --max-tokens 384 --m 24 --frac 0.2 --out-dir fk_results/qwen3_0_6b
python -m fk.analyze fk_results/qwen3_0_6b --write
```

Protocol constants (same as the thesis): `SINK=4`, `frac=0.2`, left truncation at
384 tokens, greedy reference continuation `Y`, EOS cuts the horizon (`m_eff`),
`KL(full || removed)` over the full vocabulary, "importance" = sum of row KL over
`k = 0..m_eff-1`.  Only physical deletion is used: `remove_gap` (the thesis
definition, original RoPE positions, gap at the deleted slot) is canonical;
`remove_compact` is measured only as the X2 position-policy diagnostic.

Method damage is also measured with removal: the policy's kept prompt tokens stay,
all other prompt tokens are physically deleted (original positions kept) and the
mean per-step KL / delta-NLL of `Y` is computed.  No evict/zero/neutral/swap
interventions are used anywhere.
