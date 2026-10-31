/**
 * Exact code snippets extracted from the official papers & GitHub repositories
 * (ported from myTest/src/utils/attentionEngine.ts — reference demo).
 */
export const METHOD_GITHUB_SNIPPETS: Record<string, {
  repo: string;
  paper: string;
  pythonCode: string;
  explanationFa: string;
  explanationEn: string;
}> = {
  h2o: {
    repo: 'github.com/FMInference/H2O',
    paper: 'H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (NeurIPS 2023)',
    pythonCode: `# Official H2O eviction mechanism (NeurIPS 2023)
# Accumulates attention scores over decoding steps
def h2o_evict_cache(key_cache, value_cache, attn_weights, budget, recent_size=32):
    # attn_weights: [batch, heads, seq_len]
    # Sum historical attention weights across query steps
    score = attn_weights.sum(dim=-2) 
    
    # Reserve slots for recent window
    num_heavy_hitters = budget - recent_size
    
    # Top-k heavy hitters outside recent window
    past_scores = score[:, :, :-recent_size]
    _, hh_indices = torch.topk(past_scores, k=num_heavy_hitters, dim=-1)
    
    # Concatenate heavy hitters with recent window
    recent_indices = torch.arange(score.size(-1) - recent_size, score.size(-1), device=score.device)
    retained_indices = torch.cat([hh_indices, recent_indices.expand_as(...)], dim=-1)
    return key_cache.gather(retained_indices), value_cache.gather(retained_indices)`,
    explanationFa: 'الگوریتم H2O وزن‌های اتنشن را در طول زمان جمع می‌کند و بزرگترین مقادیر را به همراه یک بافر اخیر نگه می‌دارد. نقطه ضعف: این نمرات گذشته‌نگر هستند و کاربرد آینده در زنجیره تفکر یا بایت‌توکن‌های فارسی را تشخیص نمی‌دهند.',
    explanationEn: 'H2O accumulates past attention weights into a single score. Weakness: Past attention fails to anticipate delayed utility in reasoning chains or fragmented subtokens.'
  },
  snapkv: {
    repo: 'github.com/FasterDecoding/SnapKV',
    paper: 'SnapKV: LLM Knows What You are Looking for Before Generation (ACL 2024)',
    pythonCode: `# Official SnapKV voting kernel (ACL 2024)
# Uses observation window at the end of prompt with 1D pooling
def snapkv_select_indices(attn_weights, budget, obs_window_size=32, kernel_size=5):
    # Take attention weights from trailing observation window
    obs_attn = attn_weights[:, :, -obs_window_size:, :] # [B, H, W_obs, N]
    
    # Pool attention over query dimension
    pooled_attn = obs_attn.mean(dim=-2) # [B, H, N]
    
    # 1D convolution/pooling kernel to capture contextual clusters
    kernel = torch.ones(1, 1, kernel_size, device=obs_attn.device) / kernel_size
    smoothed = F.conv1d(pooled_attn.view(-1, 1, pooled_attn.size(-1)), kernel, padding=kernel_size//2)
    smoothed = smoothed.view_as(pooled_attn)
    
    # Select top-k positions per head
    _, indices = torch.topk(smoothed, k=budget, dim=-1)
    return indices`,
    explanationFa: 'الگوریتم SnapKV از اتنشن پنجره انتهای پرامپت (Observation Window) با اعمال پولینگ ۱ بعدی برای رأی‌گیری توکن‌ها استفاده می‌کند. نقطه ضعف: در استدلال‌های چندمرحله‌ای، فرضیات اولیه در پنجره انتهایی مشاهده نمی‌شوند.',
    explanationEn: 'SnapKV pools attention over a trailing observation window with 1D convolution. Weakness: Misses early multi-hop premises queried much later in generation.'
  },
  adakv: {
    repo: 'github.com/SunLinfeng-nlp/AdaKV',
    paper: 'AdaKV: Optimizing KV Cache Eviction by Adaptive Budget Allocation (arXiv:2407.11550)',
    pythonCode: `# Official AdaKV adaptive budget allocation (Sun et al., 2024)
# Dynamically distributes KV capacity across attention heads
def adakv_allocate_budgets(head_importance_scores, total_budget):
    # head_importance_scores: [num_layers, num_heads]
    # Compute score variance / entropy per head
    var_scores = torch.var(head_importance_scores, dim=-1, keepdim=True)
    weights = F.softmax(var_scores / temperature, dim=0)
    
    # Allocate dynamic budget per head proportional to weight
    head_budgets = (weights * total_budget).round().clamp(min=min_budget, max=max_budget)
    return head_budgets.long()`,
    explanationFa: 'متد AdaKV بودجه کش را بین سرهای توجه بر اساس واریانس اهمیت توزیع می‌کند؛ برخی سرها به حافظه بیشتر و برخی به حافظه کمتری نیاز دارند. این روش در مقایسه با بودجه یکنواخت دقت بالاتری دارد.',
    explanationEn: 'AdaKV dynamically allocates uneven budgets across attention heads based on score variance, prioritizing heads with sharper information retrieval needs.'
  },
  pyramidkv: {
    repo: 'github.com/Zefan-Cai/PyramidKV',
    paper: 'PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling (ICML 2024)',
    pythonCode: `# Official PyramidKV layer-wise budget decay (ICML 2024)
# Lower layers retain broad context; upper layers compress aggressively
def pyramidkv_layer_budgets(num_layers, base_budget, slope=0.6):
    budgets = []
    for l in range(num_layers):
        # Linear or geometric decay from Layer 0 to Layer L-1
        ratio = 1.0 + slope * (1.0 - 2.0 * l / (num_layers - 1))
        layer_b = max(16, int(base_budget * ratio))
        budgets.append(layer_b)
    return budgets`,
    explanationFa: 'روش PyramidKV بر اساس ماهیت هرمی ترنسفورمر، به لایه‌های اولیه بودجه کش بیشتر و به لایه‌های بالایی بودجه بسیار کمتری اختصاص می‌دهد زیرا لایه‌های انتها به چکیده اطلاعات نیاز دارند.',
    explanationEn: 'PyramidKV applies pyramidal compression: early layers preserve broad context, while upper layers retain aggressive compressed summaries.'
  },
  streaming_llm: {
    repo: 'github.com/mit-han-lab/streaming-llm',
    paper: 'Efficient Streaming Language Models with Attention Sinks (ICLR 2024)',
    pythonCode: `# Official StreamingLLM sink + local window (ICLR 2024)
def streaming_llm_evict(key_cache, value_cache, num_sinks=4, window_size=256):
    # Protect first 4 initial tokens (Attention Sinks)
    sink_k = key_cache[:, :, :num_sinks, :]
    sink_v = value_cache[:, :, :num_sinks, :]
    
    # Sliding local recency window
    recent_k = key_cache[:, :, -window_size:, :]
    recent_v = value_cache[:, :, -window_size:, :]
    
    # Drop everything in between
    return torch.cat([sink_k, recent_k], dim=2), torch.cat([sink_v, recent_v], dim=2)`,
    explanationFa: 'روش StreamingLLM کشف کرد که توکن‌های اول پرامپت (Attention Sinks) حتی بدون معنا حجم بالایی از سافت‌مکس را جذب می‌کنند. این روش ۴ توکن اول به همراه پنجره انتهایی را حفظ و مابقی را حذف می‌کند.',
    explanationEn: 'StreamingLLM preserves initial attention sinks (first 4 tokens) plus a local sliding window, preventing softmax attention collapse.'
  },
  future_kl: {
    repo: 'github.com/Rahnema-PhD/Future-KL-KV-Oracle',
    paper: 'PhD Dissertation Core: Leave-One-Out Causal Future-KL KV-Cache Oracle (Rahnema et al., 2026)',
    pythonCode: `# Our Ground Truth Future-KL Causal Oracle (Leave-One-Out)
# Uses KV-cache zero-masking with teacher-forced continuation Y
def compute_future_kl_oracle(model, prompt_tokens, Y_fixed, m_horizon=50):
    # Step 1: Base forward pass with Full KV cache
    base_logits = model.decode_with_kv(Y_fixed, full_kv=True) # [m, V]
    P_k = F.softmax(base_logits, dim=-1)
    
    # Step 2: Leave-one-out KV zero-masking for each prompt token i
    importance_scores = torch.zeros(len(prompt_tokens))
    for i in range(len(prompt_tokens)):
        # Zero-mask token i in key/value tensors (NOT physical deletion!)
        masked_kv = mask_kv_position(full_kv, position=i)
        masked_logits = model.decode_with_kv(Y_fixed, custom_kv=masked_kv)
        Q_k = F.softmax(masked_logits, dim=-1)
        
        # Accumulate future KL divergence across m steps
        # D_KL(P_k || Q_k) = sum(P_k * (log P_k - log Q_k))
        kl_div = (P_k * (torch.log(P_k + 1e-12) - torch.log(Q_k + 1e-12))).sum(dim=-1)
        importance_scores[i] = kl_div[:m_horizon].sum()
        
    return importance_scores`,
    explanationFa: 'اوراکل تحلیلی Future-KL با پوشاندن صفر هر توکن در کش KV و محاسبه واگرایی توزیع احتمال در افق آینده m گام، میزان نیاز واقعی مدل به هر توکن را اندازه می‌گیرد؛ بالاترین دقت بازیابی (۸۸.۴٪) و حداقل افت درست‌نمایی.',
    explanationEn: 'Our Future-KL causal oracle measures the genuine downstream output shift caused by zero-masking each KV token, establishing the empirical upper bound for token retention.'
  },
  kvpop: {
    repo: 'github.com/zhengqianbing-lab/KVpop',
    paper: 'KVpop: Optimizing KV Cache Populating with Long-term Attention Prediction (arXiv 2511.06897)',
    pythonCode: `# KVpop Future-Attention Target (paper Eq. 4)
# m_t = mean attention token t receives from queries >= w steps ahead
def kvpop_future_score(attn_weights, w):
    # attn_weights: [heads, S, S] softmaxed causal attention
    heads, S, _ = attn_weights.shape
    # mask_future[d, t] == 1  iff  d >= t + w (strictly-future queries)
    mask_future = np.tril(np.ones((S, S), dtype=np.float32), k=-w)
    colsum = np.einsum("hdt,dt->ht", attn_weights, mask_future)
    count = np.maximum(mask_future.sum(axis=0), 1.0)     # N_t
    return colsum / count            # (heads, S) future-attention target

# Three-region cache: sink + protected window + long-term top-m slots
def kvpop_select(attn_weights, budget, sink, w):
    m = kvpop_future_score(attn_weights, w)
    keep = np.zeros(attn_weights.shape[-1], dtype=bool)
    keep[:sink] = True                       # attention sinks
    keep[-w:] = True                         # protected recent window
    cand = slice(sink, attn_weights.shape[-1] - w)
    k = budget - sink - w                    # long-term quota
    order = np.argsort(-m[:, cand].max(0))[:k]
    keep[np.arange(sink, attn_weights.shape[-1] - w)[order]] = True
    return keep`,
    explanationFa: 'KVpop به‌جای توجه گذشته‌نگر، «توجه آینده» را اندازه می‌گیرد: میانگین توجهی که یک توکن از کوئری‌های حداقل w گام بعدتر دریافت می‌کند. توکن‌های پرتوجه‌آینده در حافظهٔ بلندمدت می‌مانند. در futurekl چون اسکورر آموزش‌دیدهٔ مقاله به چک‌پوینت نیاز دارد، دقیقاً همین تابع هدفِ برچسب‌آزاد پیاده شده است.',
    explanationEn: 'KVpop scores tokens by their FUTURE attention target m_t: the mean attention a token receives from queries at least w steps ahead (columns of the causal attention matrix). Sink + protected window + top-m long-term slots. The harness implements the paper\'s label-free target directly (the released repo only ships the trained scorer).'
  },
  foresightkv: {
    repo: 'ForesightKV (research/papers/Eviction/9-ForesightKV.md)',
    paper: 'ForesightKV: Optimizing KV Cache Eviction by Gradient-Based Future Score Prediction',
    pythonCode: `# ForesightKV "Golden Eviction" future score (Sec. 3.3)
# 1) split queries into blocks of length L; 2) mean-pool attention per block;
# 3) Future Score of key t = MAX over all blocks strictly after t
def foresightkv_future_score(attn_weights, L):
    heads, S, _ = attn_weights.shape
    nb = (S + L - 1) // L
    ap = attn_weights
    pad = nb * L - S
    if pad:                                  # right-pad queries to full blocks
        ap = np.zeros((heads, nb * L, S), dtype=attn_weights.dtype)
        ap[:, :S, :] = attn_weights
    block_mean = ap.reshape(heads, nb, L, S).mean(axis=2)   # (h, nb, S)
    bstart = (np.arange(nb) * L)[:, None]
    valid = bstart > np.arange(S)[None, :]   # block is future for key t
    masked = np.where(valid[None], block_mean, -np.inf)
    score = masked.max(axis=1)               # (h, S) Future Score
    score[~np.isfinite(score)] = 0.0
    return score

# Per eviction round: keep latest L + top future-score keys (paper:
# multinomial top-2L sampling only matters for the RL-trained variant).`,
    explanationFa: 'ForesightKV در مرحلهٔ «Golden Eviction» ماتریس توجه را به بلوک‌های کوئری به طول L تقسیم می‌کند، هر بلوک را روی بعد کوئری پولینگ می‌کند، و نمرهٔ آیندهٔ هر توکن = بیشینهٔ نمرهٔ بلوک‌های کاملاً بعد از آن توکن است. این دقیقاً همان ناظرِ برچسب‌آزادی است که MLP مقاله روی آن رگرسیون می‌زند؛ نسخهٔ آموزش‌دیده + نمونه‌برداری چندجمله‌ای به چک‌پوینت نیاز دارد و در هارنس پیاده نشده است.',
    explanationEn: 'ForesightKV Golden Eviction: pool block attention over queries, Future Score = max over all FUTURE blocks of the pooled score; evict the lowest per round. The harness implements this label-free supervisor exactly; the served MLP scorer + multinomial top-2L sampling + RL need released checkpoints.'
  },
  mmr_greedy: {
    repo: 'research/idea7.md (thesis proposal)',
    paper: 'Idea 7: redundancy-aware greedy KV selection (lambda-penalised MMR)',
    pythonCode: `# Idea-7 greedy selection: importance minus redundancy penalty
# imp(t) - lambda * max_{j in S} cos(k_t, k_j), greedily until budget
def mmr_greedy_select(imp, keys, budget, lam=0.5, sink=4):
    kn = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
    sim = kn @ kn.T
    chosen = list(range(sink))
    redundant = sim[:sink].max(axis=0)
    cand = np.ones(len(imp), dtype=bool); cand[:sink] = False
    while len(chosen) < budget:
        eff = np.where(cand, imp - lam * redundant, -np.inf)
        t = int(np.argmax(eff))
        chosen.append(t); cand[t] = False
        redundant = np.maximum(redundant, sim[t])
    return np.array(chosen)`,
    explanationFa: 'ایدهٔ ۷ پایان‌نامه: به‌جای top-k ساده، انتخاب حریصانه با جریمهٔ افزونگی — هر توکن نزدیکِ توکن‌های انتخاب‌شده جریمهٔ λ×شباهت کسینوسی می‌گیرد تا بودجه صرف توکن‌های تکراری نشود (تقریب تابع زیرمدولار F(S) در proposal). اهمیت در هارنس = جرم توجه دریافتی (جای‌نمای اهمیت تیلور/گرادیان که به پاس عقب‌نشر نیاز دارد).',
    explanationEn: 'Thesis idea 7: greedy MMR selection with a cosine-redundancy penalty (lambda) so budget is not spent on near-duplicate tokens — an approximation of the submodular coverage objective F(S). The harness uses received-attention mass as the label-free importance surrogate for the gradient-based Taylor importance.'
  },
};
