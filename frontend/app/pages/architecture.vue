<script setup lang="ts">
/** بازرس معماری و کش KV — پورت UI کارت‌های myTest روی دادهٔ واقعی /api/models/{id}/architecture */
const { json } = useApi()

const models = ref<{ id: string }[]>([])
const modelId = ref('google/gemma-3-1b-pt')
const arch = ref<any>(null)
const err = ref('')
const ctxK = ref(4) // طول زمینهٔ هدف (هزار توکن) برای محاسبهٔ کش

onMounted(async () => {
  try {
    models.value = (await json('/api/models')).models
    if (models.value.length) modelId.value = models.value[0].id
    await load()
  } catch (e: any) { err.value = String(e) }
})

async function load() {
  err.value = ''; arch.value = null
  try { arch.value = await json(`/api/models/${encodeURIComponent(modelId.value)}/architecture`) }
  catch (e: any) { err.value = e.message || String(e) }
}

const fmtBytes = (n: number | null) => {
  if (n == null) return '—'
  if (n > 1e9) return `${(n / 1e9).toFixed(2)} GB`
  if (n > 1e6) return `${(n / 1e6).toFixed(2)} MB`
  if (n > 1e3) return `${(n / 1e3).toFixed(1)} KB`
  return `${n} B`
}
const kvAt = (kTokens: number) => (arch.value?.kv_bytes_per_token ? fmtBytes(arch.value.kv_bytes_per_token * kTokens * 1000) : '—')
</script>

<template>
  <h1>بازرس معماری و کش KV <span class="ltr muted" style="font-weight:400">(Architecture & KV-Cache Inspector)</span></h1>
  <p class="muted">
    پارامترهای واقعی <code>config.json</code> مدل + ریاضیات کش KV: <span class="mono ltr">2 × L × H_kv × d_head × bytes</span> برای هر توکن.
    همه‌چیز از کانفیگ واقعی محاسبه می‌شود، نه مقادیر از پیش نوشته‌شده.
  </p>

  <div class="card" style="margin-bottom:16px">
    <div class="row">
      <label>مدل
        <select v-model="modelId" @change="load">
          <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option>
        </select>
      </label>
      <button class="btn btn-sm" @click="load">↻ بارگذاری</button>
      <div class="field" style="margin:0">
        <input v-model.number="ctxK" type="number" min="1" max="1024" style="width:90px">
        <span class="small muted">هزار توکن (زمینهٔ هدف)</span>
      </div>
    </div>
  </div>

  <div v-if="err" class="errorbox">{{ err }}</div>

  <template v-if="arch">
    <div class="grid cols-4" style="margin-bottom:16px">
      <div class="card metric"><span class="k">نوع توجه</span><span class="v">{{ arch.attention_type }} <span v-if="arch.gqa_ratio > 1" class="small muted ltr">(GQA ×{{ arch.gqa_ratio }})</span></span></div>
      <div class="card metric"><span class="k">KV در هر توکن</span><span class="v mono">{{ fmtBytes(arch.kv_bytes_per_token) }}</span></div>
      <div class="card metric"><span class="k">کش در {{ ctxK }}K توکن</span><span class="v mono">{{ kvAt(ctxK) }}</span></div>
      <div class="card metric"><span class="k">پارامتر (تخمین)</span><span class="v mono">{{ arch.params_est_b ?? '—' }}B</span></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>جدول معماری (config واقعی)</h3>
        <table class="tbl">
          <tr><th>کلید</th><th>مقدار</th></tr>
          <tr><td class="mono ltr">model_type</td><td class="mono ltr">{{ arch.model_type ?? '—' }}</td></tr>
          <tr><td class="mono ltr">num_hidden_layers</td><td class="mono">{{ arch.num_layers ?? '—' }}</td></tr>
          <tr><td class="mono ltr">num_attention_heads</td><td class="mono">{{ arch.num_attention_heads ?? '—' }}</td></tr>
          <tr><td class="mono ltr">num_key_value_heads</td><td class="mono">{{ arch.num_kv_heads ?? '—' }}</td></tr>
          <tr><td class="mono ltr">head_dim</td><td class="mono">{{ arch.head_dim ?? '—' }}</td></tr>
          <tr><td class="mono ltr">hidden_size</td><td class="mono">{{ arch.hidden_size ?? '—' }}</td></tr>
          <tr><td class="mono ltr">intermediate_size</td><td class="mono">{{ arch.intermediate_size ?? '—' }}</td></tr>
          <tr><td class="mono ltr">vocab_size</td><td class="mono">{{ arch.vocab_size?.toLocaleString?.() ?? arch.vocab_size ?? '—' }}</td></tr>
          <tr><td class="mono ltr">max_position_embeddings</td><td class="mono">{{ arch.context_length ?? '—' }}</td></tr>
          <tr><td class="mono ltr">rope_theta</td><td class="mono ltr">{{ arch.rope_theta ?? '—' }}</td></tr>
          <tr><td class="mono ltr">sliding_window</td><td class="mono">{{ arch.sliding_window ?? '— (بدون پنجره)' }}</td></tr>
          <tr><td class="mono ltr">dtype</td><td class="mono ltr">{{ arch.dtype }} ({{ arch.dtype_bytes }}B)</td></tr>
        </table>
        <a class="linkbtn ltr" :href="arch.hf_url" target="_blank" rel="noopener">صفحهٔ HF ↗</a>
        <span v-if="arch.cached" class="pill" style="color:var(--good)">وزن‌ها کش‌شده</span>
        <span v-else class="pill" style="color:var(--warn)">نیازمند دانلود</span>
      </div>

      <div class="card">
        <h3>چرا این اعداد برای Future-KL مهم‌اند؟</h3>
        <ul class="small" style="line-height:2">
          <li><b>GQA نسبت {{ arch.gqa_ratio }}×</b>: هرچه سرهای KV کمتر، کش ارزان‌تر — ولی سیاست تخلیه هنوز روی همین کش کوچک هم لازم است (یافتهٔ معماری: GQA جایگزین تخلیه نیست، مکمل آن است).</li>
          <li><b>{{ fmtBytes(arch.kv_bytes_per_token) }} در هر توکن</b>: در زمینهٔ {{ ctxK }}K توکن دقیقاً {{ kvAt(ctxK) }} فقط برای کش یک سری — رشد خطی کش، دلیل اصلی محدودیت long-context است.</li>
          <li><b>sliding_window</b>: مدل‌های پنجره‌لغزنده (مثل Gemma) به‌طور ذاتی تاریخچهٔ دور را فراموش می‌کنند؛ benchmark ما (<NuxtLink to="/benchmark">اینجا</NuxtLink>) نشان می‌دهد این فراموشی کجا گران تمام می‌شود.</li>
          <li><b>rope_theta</b>: پایهٔ RoPE روی افقِ تعمیم‌پذیری (generalisation) اثر دارد — تحلیل لایه/هد در <NuxtLink to="/layers">لایه‌ها و هدها</NuxtLink>.</li>
        </ul>
        <div class="notice small" style="margin-top:8px">
          مقایسهٔ کش بین بودجه‌های مختلف (۵٪..۶۰٪) و محاسبهٔ VRAM پروفایل‌های کوانتیزیشن در <NuxtLink to="/stress">آزمون مقاومت</NuxtLink> (+کوانتیزیشن) و <NuxtLink to="/methods">کاتالوگ روش‌ها</NuxtLink> قابل مشاهده است.
        </div>
      </div>
    </div>
  </template>
</template>
