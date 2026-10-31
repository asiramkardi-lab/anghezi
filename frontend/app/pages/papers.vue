<script setup lang="ts">
// مقاله‌سنجی: روش‌های رسمیِ مقالات (H2O، SnapKV، PyramidKV، AdaKV، Quest، SparQ، RocketKV،
// KVzip، DuoAttention، LU-KV، DUET، …) در برابر اوراکلِ رسمیِ ایدهٔ ۶ (حذف فیزیکی تک‌توکن).
import { onMounted, ref } from 'vue'

const { get } = useApi()
const { run } = useJob()

const form = ref({ n_items: 8, m: 16, max_tokens: 256, seed: 11, frac: 0.2, max_layers: null as number | null })
const methods = ref<string[]>([])
const busy = ref(false)
const err = ref('')
const res = ref<any>(null)
const jobId = ref('')

onMounted(async () => {
  try { methods.value = (await get('/api/kv/methods')).methods } catch {}
})

async function go() {
  busy.value = true; err.value = ''
  try {
    const body: any = { ...form.value }
    if (body.max_layers == null) delete body.max_layers
    const r = await run<any>('/api/paper-bench/run', body)
    res.value = r.result; jobId.value = r.id || ''
  } catch (e: any) { err.value = e?.message || String(e) } finally { busy.value = false }
}

function pct(v: number | null) { return v == null ? '—' : (v * 100).toFixed(1) + '%' }
function num(v: number | null, d = 3) { return v == null ? '—' : v.toFixed(d) }
function bestOf(it: any): string {
  let b = '', bs = -9
  for (const [k, v] of Object.entries(it.methods || {})) {
    const s = (v as any).spearman
    if (s != null && s > bs) { bs = s; b = `${k} (${s})` }
  }
  return b
}
</script>

<template>
  <h1>مقاله‌سنجی — روش‌های رسمی مقالات در برابر اوراکل رسمی ایدهٔ ۶</h1>
  <p class="muted">
    امروزهٔ هر روشِ officially-پیاده‌سازی‌شده (docstring الگوریتم رسمی در <span class="mono">app/kv_methods</span>)
    روی آیتم‌های suite با برچسب اوراکل رسمی (جمعِ Future-KL under single-token removal) مقایسه می‌شود:
    هم‌بستگی رتبه‌ای (Spearman/Kendall)، recall@k با top-k اوراکل، Jaccard مجموعهٔ نگه‌داشته، و ΔNLL واقعی.
    کم‌هم‌بستگیِ روش‌های مبتنی بر توجهِ تجمعی (مثل H2O) زیر این تعریف، خودش یک یافته است.
  </p>

  <div class="card">
    <div class="grid4">
      <label>تعداد آیتم <input v-model.number="form.n_items" type="number" min="1" max="44" /></label>
      <label>افق m <input v-model.number="form.m" type="number" min="4" max="128" /></label>
      <label>حداکثر توکن <input v-model.number="form.max_tokens" type="number" min="32" max="1024" /></label>
      <label>seed <input v-model.number="form.seed" type="number" /></label>
      <label>frac بودجه <input v-model.number="form.frac" type="number" step="0.05" min="0.05" max="1" /></label>
      <label>حداکثر لایه (خالی=همه) <input v-model.number="form.max_layers" type="number" min="1" /></label>
    </div>
    <button class="btn" :disabled="busy" @click="go">{{ busy ? 'در حال اجرا… (هوراکی: یک فوروارد به‌ازای هر توکن)' : '▶ مقاله‌سنجی' }}</button>
    <span v-if="res" class="muted small">{{ res.n_items_ok }} آیتم · {{ methods.length }} روش · زمان {{ res.runtime_s }}s · job {{ jobId }}</span>
  </div>
  <div v-if="err" class="card warn">{{ err }}</div>

  <div v-if="res?.methods?.length" class="card">
    <h3>جدول agreement با اوراکل رسمی (مرتب‌شده بر اساس Spearman)</h3>
    <table class="tt">
      <tr>
        <th>روش</th><th>منبع</th><th>Spearman ↑</th><th>Kendall</th><th>recall@k ↑</th>
        <th>Jaccard با keptِ اوراکل</th><th>ΔNLL واقعی ↓</th><th>n</th>
      </tr>
      <tr v-for="m in res.methods" :key="m.method">
        <td class="mono">{{ m.method }}</td>
        <td class="small muted" style="max-width:340px">{{ m.source }}</td>
        <td class="mono" :style="{ color: (m.spearman ?? -9) > 0.3 ? 'var(--good)' : (m.spearman ?? 0) < 0 ? 'var(--bad, #e5534b)' : '' }">{{ num(m.spearman) }}</td>
        <td class="mono">{{ num(m.kendall) }}</td>
        <td class="mono">{{ pct(m.recall_at_k) }}</td>
        <td class="mono">{{ pct(m.jaccard_oracle) }}</td>
        <td class="mono">{{ num(m.delta_nll_mean, 4) }}</td>
        <td class="mono">{{ m.n }}</td>
      </tr>
    </table>
    <p class="small muted">
      اوراکل = حذف فیزیکی تک‌توکن با fixed continuation (تعریف رسمی). Sinks از هم‌بستگی رتبه‌ای حذف می‌شوند
      (سنجهٔ یکسان با نردبانِ Learned). ΔNLL از forward ماسکی روی continuation واقعی.
    </p>
  </div>

  <div v-if="res?.items?.length" class="card">
    <h3>جزئیات هر آیتم (Spearman هر روش)</h3>
    <details v-for="it in res.items" :key="it.idx" style="margin-bottom:6px">
      <summary class="mono small">
        <template v-if="it.error">آیتم {{ it.idx }} — خطا: {{ it.error }}</template>
        <template v-else>آیتم {{ it.idx }} ({{ it.category }}) · N={{ it.N }} · m={{ it.m }} · بهترین: {{ bestOf(it) }}</template>
      </summary>
      <div v-if="!it.error" class="small mono" style="direction:ltr; text-align:left">
        <span v-for="(v, k) in it.methods" :key="k" style="display:inline-block; min-width:230px; margin-inline-end:12px">
          {{ k }}: ρ={{ v.spearman }} · ΔNLL={{ v.delta_nll }} · J={{ v.jaccard }}
        </span>
      </div>
    </details>
  </div>
</template>

