<script setup lang="ts">
const { get } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])
onMounted(async () => { try { models.value = (await get('/api/models')).models } catch {} })

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  dataset: 'allenai/openbookqa',
  row_idx: 275 as number | null,
  custom_prompt: '',
  needle: '',
  m: 100,
})
const busy = ref(false); const error = ref(''); const res = ref<any>(null)

const DIMS = [
  { key: 'alpha', label: 'α_i — میانگین جرم توجه', short: 'α',
    desc: 'مثال: اگر ۴ سر و توجه {۰.۲, ۰.۴, ۰.۱, ۰.۳} دریافت شده باشد، α = ۰.۲۵. توکنِ پرمخاطب ⇐ احتمالاً مهم.' },
  { key: 'vnorm', label: '‖v_i‖₂ — نرم بردار مقدار', short: '‖v‖',
    desc: 'نرم اقلیدسی میانگین V روی سرها و لایه‌های global. مقدار بزرگ‌تر ⇐ اطلاعات بیشتر.' },
  { key: 'sigma', label: 'σ_i — واریانس توجه', short: 'σ',
    desc: 'توجه ناهمسان بین سرها (مثلاً سر۱: ۰.۹ و سر۲: ۰.۱) ⇐ واریانس بالا ⇐ توجه تخصصی.' },
  { key: 'entropy', label: 'H_i — آنتروپی اخیرِ وزنی', short: 'H',
    desc: 'آنتروپی وزن‌دار (با توجه) روی ۶۴ پرسشِ اخیر. H پایین ⇐ پرسش‌های متمرکز به آن توکن توجه می‌کنند.' },
  { key: 'position', label: 'pos_i — موقعیت نرمال‌شده', short: 'pos',
    desc: 'توکن در موقعیت ۵۰ از ۱۰۰ ⇐ pos = ۰.۵. موقعیت در بازه [۰,۱].' },
] as { key: string; label: string; short: string; desc: string }[]

async function runFeatures() {
  busy.value = true; error.value = ''
  try {
    const { result } = await run<any>('/api/features/run', { ...form })
    res.value = result
  } catch (e: any) { error.value = e.message || String(e) } finally { busy.value = false }
}

function dimArr(key: string) { return res.value?.state5?.[key] || [] }
function step(key: string) {
  const a = dimArr(key).filter((v: number) => Number.isFinite(v))
  if (!a.length) return 1
  const lo = Math.min(...a), hi = Math.max(...a)
  return hi - lo > 1e-9 ? (v: number) => 0.12 + 0.88 * ((v - lo) / (hi - lo)) : () => 0.5
}
function corrPairs() {
  return Object.entries(res.value?.correlations || {}).sort((a, b) => Math.abs((b[1] as any)[0]) - Math.abs((a[1] as any)[0])) as [string, [number, number]][]
}
</script>

<template>
  <h1>تب ۳ — وضعیت (State): بردار ویژگی ۵بُعدی هر توکن</h1>
  <p class="muted">در هر گام رمزگشایی مدل یک بردار ۵بُعدی برای هر توکنِ حافظه می‌سازیم:
    <b>x_i = (α_i, ‖v_i‖₂, σ_i, H_i, pos_i)</b> — همه از forward واقعی مدل خوانده می‌شوند (پورت 4-features.py) و با اهمیتِ معیار مرجع بهینه همبستگی‌سنجی می‌شوند.</p>

  <div class="card">
    <div class="grid4">
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>دیتاست <input v-model="form.dataset" /></label>
      <label>ردیف <input type="number" v-model.number="form.row_idx" /></label>
      <label>متن دستی <input v-model="form.custom_prompt" placeholder="(جایگزین دیتاست)" /></label>
    </div>
    <button class="btn" :disabled="busy" @click="runFeatures">{{ busy ? 'در حال استخراج…' : '▶ محاسبهٔ ویژگی‌های واقعی' }}</button>
    <span v-if="res" class="muted small"> N={{ res.N }} · لایه‌ها={{ res.n_layers }} · ویژگی‌ها={{ res.n_features }} · لایه‌های global برای ‖v‖: {{ res.n_global_layers }}</span>
  </div>
  <div v-if="error" class="card warn">{{ error }}</div>

  <template v-if="res">
    <div class="grid4">
      <div v-for="d in DIMS" :key="d.key" class="card dimcard">
        <h3>{{ d.label }}</h3>
        <p class="small muted">{{ d.desc }}</p>
        <p class="mono dimv" v-if="dimArr(d.key).length">{{ dimArr(d.key)[0].toFixed(4) }} … {{ dimArr(d.key)[dimArr(d.key).length - 1].toFixed(4) }}</p>
      </div>
    </div>

    <div class="card">
      <h3>بردار ۵بُعدی روی توکن‌ها (نرمال‌سازی هر بُعد در [۰,۱])</h3>
      <div class="tokrows">
        <div class="tokline" v-for="i in Math.min(80, res.N)" :key="i">
          <span class="tokid mono">{{ i - 1 }}</span>
          <span class="tok mono">{{ res.tokens_text[i - 1] }}</span>
          <span v-for="d in DIMS" :key="d.key" class="cell mono"
                :style="{ background: `rgba(125,107,255,${step(d.key)(dimArr(d.key)[i - 1])})` }"
                :title="`${d.label}: ${dimArr(d.key)[i - 1].toFixed(4)}`">{{ dimArr(d.key)[i - 1].toFixed(2) }}</span>
        </div>
      </div>
      <p class="small muted">ستون‌ها: α · ‖v‖ · σ · H · pos. شدت رنگ = مقدارِ نرمال‌شدهٔ واقعی.</p>
    </div>

    <div class="card">
      <h3>همبستگی ویژگی‌ها با اهمیتِ معیار مرجع بهینه (Spearman)</h3>
      <div v-for="[name, [r, p]] in corrPairs().slice(0, 15)" :key="name" class="polrow">
        <span class="mono" style="width:200px; font-size:11px">{{ name }}</span>
        <div class="track"><div class="fill" :style="{ width: Math.abs(r) * 100 + '%',
             background: r > 0 ? 'var(--good)' : 'var(--bad)' }" /></div>
        <span class="mono">{{ r.toFixed(3) }}</span><span class="muted small">p={{ p.toFixed(4) }}</span>
      </div>
    </div>
  </template>
</template>
