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
  prompt_field: '',
  answer_field: '',
  custom_prompt: '',
  needle: '',
  scheme: 'remove',
  metric: 'kl',
  normalization: 'max',
  temperature: 1.0,
  sink: 4,
  frac: 0.2,
  m: 100,
})
const policies = reactive({ oracle: true, h2o: true, position: true, streaming: true, random: true })
const runKv = ref(false)   // run the 21-method kv_bench zoo (real attn + real Q/K)

const busy = ref(false); const error = ref(''); const res = ref<any>(null); const expand = ref(false)

async function runOracle() {
  busy.value = true; error.value = ''
  const body: any = { ...form, policies: Object.keys(policies).filter((k) => (policies as any)[k]) }
  if (runKv.value) body.kv_methods = 'all'
  try {
    const { result } = await run<any>('/api/oracle/run', body)
    res.value = result
  } catch (e: any) { error.value = e.message || String(e) } finally { busy.value = false }
}

function schemeList() {
  return ['evict', 'remove', 'zero'].filter((s) => res.value?.[s])
}
function perSchemeRows() {
  const out: any[] = []
  for (const s of schemeList()) {
    const d = res.value[s]
    if (!d) continue
    out.push({ scheme: s, sum: d.sum, mean: d.mean, max: d.max, n: d.imp_raw?.length })
  }
  return out
}
function bench() {
  return res.value?.policies?.policies?.slice().sort((a: any, b: any) => a.delta_nll - b.delta_nll) || []
}
function kvRank() {
  return res.value?.kv_methods?.methods?.slice().sort((a: any, b: any) => a.delta_nll - b.delta_nll) || []
}
function kvScale() {
  const v = kvRank().map((x: any) => Math.abs(x.delta_nll)); return Math.max(0.01, ...v)
}
function maxScale() {
  const vals = (res.value?.imp_norm || res.value?.imp_raw || []).slice(0, 100)
  return Math.max(1, ...vals)
}
function cellClass(i: number) {
  if (res.value?.evidence_idx?.includes(i)) return 'tp ev'
  if (res.value?.oracle_kept?.includes(i)) return 'tp ke'
  return 'tp'
}
</script>

<template>
  <h1 class="tip" title="معیار مرجع بهینه (Future-KL Oracle): درون‌بینیِ leave-one-out که اهمیت هر واحد KV را با بازمحاسبهٔ واقعیِ logits (Future-KL) در افق m می‌سنجد و خطِّ مرجعِ بالاییِ (upper-bound) سیاست‌های نگهداشت KV است.">تب ۲ — ایده ۶: معیار مرجع بهینه (Future-KL Oracle) با تمام پارامترها + مقایسه با سایر روش‌ها</h1>
  <p class="muted">معیارِ مرجعِ بهینه (تعریف رسمی ایدهٔ ۶): برای هر توکن t_i یک حذفِ فیزیکیِ تکی از پرامپت (P^(-i)) + الحاق همان ادامهٔ ثابت Y؛
    اهمیت(t_i) = مجموعِ KL روی همهٔ m موقعیتِ آینده. واحدِ سنجش همیشه «یک توکن» است. متدیک واگرایی و روش‌های جایگزینِ ablation
    (evict / zero) قابل انتخاب‌اند — سپس مقایسهٔ ΔNLL واقعی با H2O، موقعیت، StreamingLLM و تصادفی.
    <b class="tip" title="نرخ بازیابی معیار (Evidence Recall): سهمِ توکن‌های بازهٔ معیار (پاره‌ی باید-بازیابیِ تعبیه‌شده در متن) که سیاست در بودجهٔ KV نگه می‌دارد;">
      «نرخ بازیابی معیار (Evidence Recall)»</b> صحت معیار مرجع بهینه را با بازهٔ معیارِ شناخته‌شده می‌سنجد.</p>

  <div class="card grid3">
    <div>
      <h3>مدل و داده</h3>
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <div class="row2">
        <label>دیتاست <input v-model="form.dataset" /></label>
        <label>ردیف <input v-model="form.row_idx" type="number" /></label>
      </div>
      <label>ورود دستی <textarea v-model="form.custom_prompt" rows="2" placeholder="متن دلخواه…" /></label>
      <label class="tip" title="بازهٔ معیار (Evidence Span): پاره‌ای از متن ورودی که به‌عنوان «واقعیتِ باید-بازیابی» تعبیه می‌شود؛ توکن‌هایی که گسترهٔ کاراکترشان با آن هم‌پوشانی دارد «توکن معیار» شمرده می‌شوند و مبنایِ نرخ بازیابی معیار (Evidence Recall) و برجسته‌سازی در جدول توکن‌ها هستند. خالی بگذارید تا فقط اهمیت/ΔNLL سنجیده شود.">بازهٔ معیار (اختیاری) <input v-model="form.needle" /></label>
      <label>فیلدهای ورودی/خروجی مرجع (اختیاری) <div class="row2">
        <input v-model="form.prompt_field" placeholder="prompt (ورودی)" /><input v-model="form.answer_field" placeholder="output (مرجع)" /></div></label>
    </div>
    <div>
      <h3>پارامترهای معیار مرجع بهینه (ایده ۶)</h3>
      <div class="row2">

        <label>متریک <select v-model="form.metric"><option value="kl">KL</option><option value="reverse_kl">Reverse-KL</option><option value="jsd">JSD</option></select></label>
      </div>
      <div class="row2">
        <label>نرمال‌سازی <select v-model="form.normalization"><option value="max">max</option><option value="minmax">minmax</option><option value="softmax">softmax</option><option value="zscore">zscore</option></select></label>
        <label>دما <input type="number" step="0.1" min="0.1" max="5" v-model.number="form.temperature" /></label>
      </div>
      <div class="row2">
        <label>frac <input type="range" min="0.05" max="0.6" step="0.025" v-model.number="form.frac" /><span class="mono">{{ Math.round(form.frac * 100) }}%</span></label>
        <label class="tip" title="افق m: طولِ دنبالهٔ مرجعی که NLL/معیار مرجع بهینه روی آن اندازه‌گیری می‌شود. پیش‌فرض ۱۰۰؛ حداکثر واقعی = طولِ کانتکستِ مدل منهای طولِ ورودی (اسلایدر تا ۱۰۰؛ برای بیشتر از ۱۰۰ در کادر عددی بنویسید).">m <input type="range" min="4" max="100" step="1" v-model.number="form.m" /><span class="mono">{{ form.m }}</span> <input type="number" min="4" max="4096" v-model.number="form.m" style="width:70px" /></label>
      </div>
      <div class="row2">
        <label>sink <input type="number" v-model.number="form.sink" /></label>
      </div>
    </div>
    <div>
      <h3>سیاست‌های مقایسه</h3>
      <label class="chk" v-for="p in ['oracle','h2o','position','streaming','random']" :key="p">
        <input type="checkbox" v-model="(policies as any)[p]" /> {{ p }}
      </label>
      <label class="chk tip" title="اجرای هر ۲۱ روشِ Zooِ kv_bench_v2 روی دادهٔ واقعیِ مدل: توجهِ لایه‌به‌لایهٔ واقعی + بردارهای Q/K واقعیِ پس از RoPE، سپس ΔNLL واقعیِ مجموعهٔ نگهداریِ هر روش (کنسنسوسِ چندلایه در بودجهٔ frac).">
        <input type="checkbox" v-model="runKv" /> هر ۲۱ روش KV-Eviction (kv_bench_v2)
      </label>
      <button class="btn" :disabled="busy" @click="runOracle">{{ busy ? 'در حال محاسبه…' : '▶ اجرا' }}</button><br />
      <button v-if="res" class="linkbtn" @click="expand = !expand">{{ expand ? 'بستن جدول توکن‌ها' : 'باز کردن جدول توکن‌ها' }}</button>
    </div>
  </div>

  <div v-if="error" class="card warn">{{ error }}</div>
  <div v-if="res" class="card">
    <div class="grid3">
      <div>
        <h3>خلاصه — انتخابی: {{ form.scheme }} / {{ form.metric }} / {{ form.normalization }}</h3>
        <p class="small">N={{ res.N }} · m={{ res.m }} (مؤثر {{ res.m_eff }}) · افقی؟ {{ res.truncated ? 'بله' : 'خیر' }}
          · زمان {{ (res.runtime_s || 0).toFixed(1) }}s · {{ res.device }}</p>
        <table class="tt">
          <tr v-for="s in perSchemeRows()" :key="s.scheme"><td>∑ {{ s.scheme }}</td><td class="mono">{{ s.sum?.toFixed(4) }}</td>
            <td class="mono muted">mean {{ s.mean?.toFixed(4) }} · max {{ s.max?.toFixed(4) }}</td></tr>
        </table>
        <p class="small muted">مجموع «آینده‌KL»: <b class="mono">{{ res.estimated_future_kl?.toFixed(3) }}</b> ·
          retained {{ res.retained_count }} / {{ res.N }} (بودجه {{ Math.round((res.budget_ratio || 0) * 100) }}%)</p>
      </div>
      <div style="grid-column: span 2">
        <h3>مقایسهٔ ΔNLL واقعی با سایر روش‌ها</h3>
        <div v-for="p in bench()" :key="p.policy" class="polrow">
          <span class="mono" style="width:100px">{{ p.policy }}</span>
          <div class="track"><div class="fill" :style="{width: Math.min(100, Math.abs(p.delta_nll) * 40) + '%',
              background: p.policy === 'oracle' ? 'var(--good)' : p.policy === 'h2o' ? 'var(--warn)' : 'var(--accent)'}" /></div>
          <span class="mono">{{ p.delta_nll?.toFixed(4) }}</span>
          <span class="muted small">overlap {{ ((p.overlap_with_oracle || 0) * 100).toFixed(0) }}%</span>
        </div>
        <p class="small">مرجع nll_ref = <span class="mono">{{ res.policies?.nll_ref }}</span></p>
      </div>
    </div>
  </div>

  <div v-if="res?.kv_methods && res.kv_methods.methods?.length" class="card">
    <h3 class="tip" title="اهمیتِ هر توکنِ تولیدشده از دیدِ هر روشِ kv_bench_v2 — روی دادهٔ واقعی (توجهِ لایه‌به‌لایهٔ واقعی + Q/K واقعیِ پس از RoPE). یک روش را انتخاب کن تا رنگِ هر توکن = اهمیتِ آن از دیدِ همان روش شود؛ روی هر توکن بزن تا امتیازِ همهٔ روش‌ها برای آن توکن باز شود.">
      اهمیتِ هر توکن بر اساس هر روش (دادهٔ واقعی: <span class="mono">{{ res.kv_methods.kq_source }}</span> Q/K · {{ res.kv_methods.n_layers }} لایه · بودجهٔ لایه‌ای {{ res.kv_methods.budget }})</h3>
    <KvMethodsTokenTable
      :tokens="res.tokens" :methods="res.kv_methods.methods"
      :evidence-idx="res.evidence_idx" :oracle-kept="res.oracle_kept" :n="res.N" />

    <details class="kvrank" open>
      <summary>مرتب‌سازیِ روش‌ها بر اساس ΔNLL واقعی (نمرهٔ تجمیعی) — کوچک‌تر = بهتر</summary>
      <div v-for="r in kvRank()" :key="r.method" class="polrow">
        <span class="mono" style="width:120px">{{ r.method }}</span>
        <div class="track"><div class="fill" :style="{width: Math.min(100, (Math.abs(r.delta_nll) / kvScale()) * 100) + '%',
            background: r.delta_nll <= 0.0005 ? 'var(--good)' : r.delta_nll <= 0.3 ? 'var(--warn)' : 'var(--bad)'}" /></div>
        <span class="mono" :style="{color: r.delta_nll <= 0.0005 ? 'var(--good)' : ''}">{{ r.delta_nll > 0 ? '+' : '' }}{{ r.delta_nll?.toFixed(4) }}</span>
        <span class="muted small" style="width:130px">نگهداشت {{ Math.round((r.kept_fraction || 0) * 100) }}%</span>
      </div>
      <p class="small">مرجع nll_ref = <span class="mono">{{ res.kv_methods.nll_ref }}</span></p>
    </details>
  </div>

  <div v-if="res && expand" class="card">
    <h3>اهمیت هر توکن + نگهداری توسط سیاست‌ها + بازهٔ معیار (سبز=توکن معیار، آبی=نگهداشته‌شده توسط معیار مرجع بهینه)</h3>
    <div class="toktable">
      <template v-for="(t, i) in res.tokens.slice(0, 200)" :key="i">
        <span :class="cellClass(i)"><i>{{ i }}</i>{{ t }}<b>{{ (res.imp_norm?.[i] ?? 0).toFixed(2) }}</b></span>
      </template>
    </div>
    <p class="small muted">هر کاشی: شماره توکن / رشته / مقدار نرمال‌شدهٔ اهمیت. سبز پس‌زمینه = <b>توکن معیار</b> (هم‌پوشان با بازهٔ معیار)؛ کادر آبی = در مجموعهٔ نگه‌داشته‌شدهٔ معیار مرجع بهینه.</p>
  </div>

  <ImportanceLab v-if="res" :res="res" />
</template>
