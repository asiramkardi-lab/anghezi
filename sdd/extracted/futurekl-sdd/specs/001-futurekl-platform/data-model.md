# Data Model
**ConfigFingerprint**: model_id, dtype, semantics, kl_direction, sink, m, m_eff?, seed, max_tokens, code_version, torch/transformers versions.
**Job**: id(uuid), kind, params(JSON), config_hash, status ∈ {queued, running, succeeded, failed, cancelled, interrupted}, progress{done,total,message}, result(JSON|null), error(str|null), created_at, started_at, finished_at.
 انتقال‌ها: queued→running→{succeeded|failed|cancelled}; running→interrupted (ری‌استارت)؛ queued→cancelled. حالت پایانی تغییرناپذیر.
**OracleResult**: tokens[{i,text,id,is_sink,score|null,rank|null}], m_eff, continuation_text, truncated, timing, warnings[], limitations[], fingerprint.
**SanityReport**: items[{index,n_tokens,m_eff,dnll_top,dnll_random,dnll_bottom,skipped_reason?}], aggregate{n,mean_*,p_*}, verdict{label,alpha,explanation_key}, warnings, limitations, fingerprint.
**StabilityReport**: items[{index,pairs:{greedy_sampled,greedy_gold}:{rho,jaccard}}], summary, exceptions[].
**CrossModelReport**: items[{index,n_tokens,rho,jaccard}], mean_rho, min_rho, tokenization_checked:true.
**BenchMatrix**: rows[{method,kind: published|baseline|ceiling|internal|proxy, per_set{rho|null,...}, mean_rho|null, dnll, jaccard}].
**SurrogateRun**: dataset{train,val,holdout by prompt}, models[{name,rho_val,rho_holdout,cost_ms_per_token}], fingerprint.
Validation: score finite یا null؛ rank 1..N−SINK؛ frac∈(0,0.5]؛ n∈[5,200].
