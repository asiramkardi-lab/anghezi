<script setup lang="ts">
const { get, post } = useApi()
const { run } = useJob()

const models = ref<{ id: string }[]>([])
const datasets = ref<{ id: string }[]>([])
onMounted(async () => {
  try { models.value = (await get('/api/models')).models } catch {}
  try { datasets.value = (await get('/api/datasets')).datasets } catch {}
})

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  dataset: 'allenai/openbookqa',
  split: 'test',
  row_idx: 275 as number | null,
  custom_prompt: '',
  needle: '',
  frac: 0.2,
  m: 100,
  metric: 'kl',
  scheme: 'remove',
  normalization: 'max',
  temperature: 1.0,
  sink: 4,
})
const busy = ref(false)
const error = ref('')
const res = ref<any>(null)
const runKv = ref(false)   // run the full kv_bench_v2 zoo (per-token, per-method importance)

async function runOracle() {
  busy.value = true; error.value = ''
  const body: any = { ...form }
  if (runKv.value) body.kv_methods = 'all'
  try {
    const { result } = await run<any>('/api/oracle/run', body)
    res.value = result
  } catch (e: any) {
    error.value = e.message || String(e)
  } finally { busy.value = false }
}

function bench() {
  return res.value?.policies?.policies?.slice().sort((a: any, b: any) => a.delta_nll - b.delta_nll) || []
}
function maxImp() { return Math.max(1, ...(res.value?.imp_raw?.slice(0, 80) || [1])) }
</script>

<template>
  <h1>تب ۱ — اجرای مدل روی یک نمونه و بررسی اثر پارامترها</h1>
  <p class="muted">یک نمونه (دیتاست یا ورود دستی) انتخاب کن، اجرا کن، سپس هر پارامتر را تغییر بده و اثرش را روی اعداد واقعی ببین — هیچ عددی تخمین نیست، همه از re-forward مدل می‌آیند.</p>

  <div class="card grid2">
    <div>
      <h3>مدل و داده</h3>
      <label>مدل <select v-model="form.model_id">
        <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option>
      </select></label>
      <div class="row2">
        <label>دیتاست <input v-model="form.dataset" placeholder="allenai/openbookqa" /></label>
        <label>ردیف <input type="number" v-model.number="form.row_idx" /></label>
      </div>
      <label>ورود دستی (جایگزین دیتاست) <textarea v-model="form.custom_prompt" rows="3" placeholder="متن دلخواه را اینجا بنویس…" /></label>
      <label class="tip" title="بازهٔ معیار (Evidence Span): پاره‌ای از متن ورودی که به‌عنوان «واقعیتِ باید-بازیابی» تعبیه می‌شود؛ توکن‌هایی که گسترهٔ کاراکترشان با آن هم‌پوشانی دارد «توکن معیار» شمرده می‌شوند و شالودهٔ نرخ بازیابی معیار (Evidence Recall) و هایلایت هستند. اختیاری — رشته باید در متن باشد.">بازهٔ معیار (Evidence Span) <input v-model="form.needle" placeholder="رشتهٔ دقیقِ داخل متن (اختیاری)" /></label>
      <button class="btn" :disabled="busy" @click="runOracle">{{ busy ? 'در حال اجرا…' : '▶ اجرای معیار مرجع بهینه' }}</button>
      <span v-if="res" class="muted small">N={{ res.N }} · m={{ res.m }} · {{ (res.runtime_s || 0).toFixed(1) }}s · {{ res.device }}</span>
    </div>

    <div>
      <h3>پارامترهای اثرگذار</h3>
      <div class="row2">
        <label>بودجه kv (frac) <input type="range" min="0.05" max="0.6" step="0.025" v-model.number="form.frac" />
          <span class="mono">{{ Math.round(form.frac * 100) }}%</span></label>
        <label class="tip" title="افق m: طولِ دنبالهٔ مرجعی که NLL/معیار مرجع بهینه روی آن اندازه‌گیری می‌شود. پیش‌فرض ۱۰۰؛ حداکثر واقعی = طولِ کانتکستِ مدل منهای طولِ ورودی (اسلایدر تا ۱۰۰؛ برای بیشتر از ۱۰۰ در کادر عددی بنویسید).">افق m <input type="range" min="4" max="100" step="1" v-model.number="form.m" />
          <span class="mono">{{ form.m }}</span> <input type="number" min="4" max="4096" v-model.number="form.m" style="width:70px" /></label>
      </div>
      <div class="row2">
        <label>متریک
        <select v-model="form.metric"><option value="kl">KL</option><option value="reverse_kl">Reverse-KL</option><option value="jsd">JSD</option></select></label>
        <label class="tip" title="روش مداخله (Intervention scheme): معیارِ مرجع و پیش‌فرضِ ایده remove است — حذفِ فیزیکیِ توکن از ورودی با حفظِ جایگاه‌ها. دو گزینهٔ دیگر فقط تغییرِ کنترل‌شده (ablation)‌اند: evict = ماسک‌کردنِ توکن در حافظۀ KV (توکن در حافظه می‌ماند ولی توجه آن را نمی‌بیند؛ معادلِ سرویسِ واقعی) و zero = صفرکردنِ بردارِ ورودی (توکن و جایگاه می‌مانند، معنا پاک می‌شود).">روش مداخله
        <select v-model="form.scheme"><option value="both">evict + remove</option><option value="evict">evict</option><option value="remove">remove</option><option value="zero">zero-out</option><option value="all3">هر سه</option></select></label>
      </div>
      <div class="row2">
        <label>نرمال‌سازی
        <select v-model="form.normalization"><option value="max">max</option><option value="minmax">min-max</option><option value="softmax">softmax</option><option value="zscore">z-score</option></select></label>
        <label>دما <input type="number" step="0.1" min="0.1" max="5" v-model.number="form.temperature" /></label>
      </div>
      <label>توکن‌های sink <input type="number" min="0" max="8" v-model.number="form.sink" /></label>
      <label class="chk tip" style="margin-top:6px" title="اجرای هر روشِ kv_bench_v2 روی دادهٔ واقعیِ مدل (توجهِ لایه‌به‌لایهٔ واقعی + Q/K واقعی) تا اهمیتِ هر توکن را، روش‌به‌روش، ببینی.">
        <input type="checkbox" v-model="runKv" /> اهمیتِ هر توکن به روش‌های kv_bench_v2
      </label>
    </div>
  </div>

  <div v-if="error" class="card warn">{{ error }}</div>

  <div v-if="res" class="grid2">
    <div class="card">
      <h3 class="tip" title="دنبالهٔ مرجع (Reference continuation): خروجی greedy مدل روی کل بافت ورودی که NLL حذف/سیاست‌ها روی آن اندازه‌گیری می‌شود.">دنبالهٔ پیش‌بینی‌شده‌ی مرجع (Continuation)</h3>
      <p class="mono answer">{{ res.continuation || '—' }}</p>
      <p class="muted small">∑ Future-KL = <b class="mono">{{ res.estimated_future_kl?.toFixed(3) }}</b> ·
        max imp = {{ res.max_importance?.toFixed(4) }} · نگهداشته‌شده {{ res.retained_count }}/{{ res.N }}</p>
      <h3 style="margin-top:14px">اهمیت توکن‌ها (۸۰ توکن اول)</h3>
      <div class="bars">
        <div v-for="(v,i) in res.imp_raw.slice(0,80)" :key="i" class="bar"
             :style="{height: (8 + (v / maxImp()) * 46) + 'px'}" :title="`#${i} = ${v.toFixed(4)}`" />
      </div>
    </div>
    <div class="card">
      <h3>مقایسهٔ واقعی سیاست‌ها (ΔNLL)</h3>
      <div v-for="p in bench()" :key="p.policy" class="polrow">
        <span class="mono" style="width:110px">{{ p.policy }}</span>
        <div class="track"><div class="fill"
             :style="{width: Math.min(100, Math.abs(p.delta_nll) * 30) + '%',
                      background: p.policy === 'oracle' ? 'var(--good)' : 'var(--accent)'}" /></div>
        <span class="mono">{{ p.delta_nll?.toFixed(4) }}</span>
        <span class="muted small">overlap: {{ ((p.overlap_with_oracle || 0) * 100).toFixed(0) }}%</span>
      </div>
      <p class="small muted">نرخ بازیابی معیار (معیار مرجع بهینه): {{ res.evidence_recall?.oracle != null
        ? (res.evidence_recall.oracle * 100).toFixed(1) + '% از توکن‌های معیار در مجموعهٔ نگه‌داشته‌شده'
        : 'برای آن، «بازهٔ معیار» را داخل متن وارد کن.' }}</p>
    </div>
  </div>

  <div v-if="res?.kv_methods && res.kv_methods.methods?.length" class="card">
    <h3 class="tip" title="اهمیتِ هر توکنِ تولیدشده از دیدِ هر روشِ kv_bench_v2 — روی دادهٔ واقعیِ مدل (توجهِ لایه‌به‌لایهٔ واقعی + Q/K واقعیِ پس از RoPE). یک روش را انتخاب کن تا رنگِ هر توکن = اهمیتِ آن از دیدِ همان روش شود؛ روی هر توکن بزن تا امتیازِ همهٔ روش‌ها برای آن توکن باز شود.">
      اهمیتِ هر توکن بر اساس هر روش (دادهٔ واقعی: <span class="mono">{{ res.kv_methods.kq_source }}</span> Q/K · {{ res.kv_methods.n_layers }} لایه)</h3>
    <KvMethodsTokenTable
      :tokens="res.tokens" :methods="res.kv_methods.methods"
      :evidence-idx="res.evidence_idx" :oracle-kept="res.oracle_kept" :n="res.N" />
  </div>

  <ImportanceLab v-if="res" :res="res" />
</template>
