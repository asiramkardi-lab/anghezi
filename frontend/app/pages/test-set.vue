<script setup lang="ts">
const { get, post } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])
onMounted(async () => { try { models.value = (await get('/api/models')).models } catch {} })

const build = reactive({ n: 100, include_real: true, lengths: '1000,2000,4000' })
const buildBusy = ref(false); const buildRes = ref<any>(null); const buildErr = ref('')
const suiteInfo = ref<any>(null)

const evalForm = reactive({ model_id: 'google/gemma-3-1b-pt', limit: 4, m: 100, frac: 0.2 })
const evalBusy = ref(false); const evalErr = ref(''); const evalRes = ref<any>(null)

async function doBuild() {
  buildBusy.value = true; buildErr.value = ''
  try {
    buildRes.value = await post('/api/test-set/build', {
      n: build.n, include_real: build.include_real,
      lengths: build.lengths.split(',').map((s) => Number(s.trim())).filter(Boolean),
    })
    await refresh()
  } catch (e: any) { buildErr.value = e.message || String(e) } finally { buildBusy.value = false }
}
async function refresh() {
  try { suiteInfo.value = await get('/api/test-set') } catch {}
}
onMounted(refresh)

async function doEval() {
  evalBusy.value = true; evalErr.value = ''
  try {
    const { result } = await run<any>('/api/test-set/run', { ...evalForm })
    evalRes.value = result
  } catch (e: any) { evalErr.value = e.message || String(e) } finally { evalBusy.value = false }
}
</script>

<template>
  <h1 class="tip" title="مجموعهٔ دادهٔ آزمون (Benchmark Suite): مجموعهٔ استانداردِ ترکیبی از سناریوهای سنجش (synthetic NIAH / بازیابی-دقیق + دیتاست‌های واقعی HF) که سیاست‌های نگهداشت KV روی آن به‌صورت کمی ارزیابی می‌شوند; بر پایهٔ پیوست ۱-suite_build.py.">تب ۵ — ساخت مجموعهٔ دادهٔ آزمون (Suite) و ارزیابی روش‌ها روی آن</h1>
  <p class="muted">ساخت مجموعهٔ دادهٔ آزمون ترکیبی: <b>synthetic NIAH / KV-retrieval</b> با
    <span class="tip" title="بازهٔ معیار (Evidence Span): پارهٔ دقیقِ شناخته‌شده‌ای که در متن ورودی جاسازی می‌شود؛ توکن‌هایِ هم‌پوشان با آن، مبنایِ سنجشِ «نرخ بازیابی معیار (Evidence Recall)» هستند — شاخصِ اعتبارِ معیار مرجع بهینه/سیاست‌ها.">بازهٔ معیارِ دقیقِ شناخته‌شده</span> (شواهدِ واقعی برای سنجشِ نرخ بازیابی معیار) +
    بارگذارهای واقعی HF (پرسش کوتاه، CoT ریاضی، MCQ، کد، چندنفره، چندسندی) — سپس معیار مرجع بهینه و همهٔ سیاست‌ها روی رکوردها اجرا می‌شوند.</p>

  <div class="grid2">
    <div class="card">
      <h3>ساخت مجموعهٔ دادهٔ آزمون</h3>
      <div class="row2">
        <label>تعداد کل <input type="number" v-model.number="build.n" /></label>
        <label>طول‌های synthetic <input v-model="build.lengths" /></label>
      </div>
      <label class="chk"><input type="checkbox" v-model="build.include_real" /> شامل دیتاست‌های واقعی HF (دانلود ممکن است طول بکشد)</label><br />
      <button class="btn" :disabled="buildBusy" @click="doBuild">{{ buildBusy ? 'در حال ساخت…' : '⚙ ساخت مجموعهٔ دادهٔ آزمون' }}</button>
      <div v-if="buildRes" class="small">
        <p class="good">محل: <span class="mono">{{ buildRes.out }}</span> — <b>{{ buildRes.records }}</b> رکورد</p>
        <p class="muted">توزیع: <span class="mono">{{ JSON.stringify(buildRes.counts) }}</span></p>
        <p v-if="buildRes.warnings?.length" class="warn small">هشدارها: {{ buildRes.warnings }}</p>
      </div>
    </div>
    <div class="card">
      <h3>وضعیت مجموعهٔ دادهٔ آزمون</h3>
      <div v-if="!suiteInfo?.exists" class="muted">هنوز ساخته نشده است.</div>
      <template v-else>
        <p><b>{{ suiteInfo.records }}</b> رکورد در <span class="mono">data/test_set.jsonl</span></p>
        <div class="cats">
          <span v-for="(c, k) in suiteInfo.categories" :key="k" class="pill">{{ k }}: {{ c }}</span>
        </div>
        <table v-if="suiteInfo.sample?.length" class="tt">
          <tr><th>idx</th><th>دسته</th><th class="tip" title="آیا این رکورد دارای بازهٔ معیارِ دقیقِ شناخته‌شده (evidence span) است که مبنایِ نرخ بازیابی معیار باشد؟">بازهٔ معیار</th></tr>
          <tr v-for="s in suiteInfo.sample" :key="s.idx"><td>{{ s.idx }}</td><td>{{ s.category }}</td>
            <td class="mono small">{{ s.has_evidence ? '✔ دارای بازهٔ معیار' : '—' }}</td></tr>
        </table>
      </template>
    </div>
  </div>

  <div class="card">
    <h3>ارزیابی واقعی روش‌ها روی مجموعهٔ دادهٔ آزمون</h3>
    <div class="grid4">
      <label>مدل <select v-model="evalForm.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>تعداد نمونه <input type="number" v-model.number="evalForm.limit" /></label>
      <label class="tip" title="افق m: طولِ دنبالهٔ مرجعی که NLL روی آن سنجیده می‌شود. پیش‌فرض ۱۰۰؛ بیشینه واقعی = طول کانتکست منهای طول ورودی.">m <input type="number" v-model.number="evalForm.m" min="4" max="4096" /></label>
      <label>frac <input type="number" step="0.05" v-model.number="evalForm.frac" /></label>
    </div>
    <button class="btn" :disabled="evalBusy || !suiteInfo?.exists" @click="doEval">{{ evalBusy ? 'در حال اجرا روی GPU…' : '▶ اجرای ارزیابی' }}</button>
    <span v-if="evalRes" class="muted small"> {{ evalRes.limit }} نمونه، {{ evalRes.dropped }} نمونه به‌خاطر طول حذف شد · {{ evalRes.device }}</span>
  </div>
  <div v-if="buildErr" class="card warn">{{ buildErr }}</div>
  <div v-if="evalErr" class="card warn">{{ evalErr }}</div>

  <div v-if="evalRes?.categories?.length" class="card">
    <h3>جدول مقایسهٔ روش‌ها به تفکیک دسته (واقعی)</h3>
    <table class="tt">
      <tr><th>دسته</th><th>n</th><th>میانگین N</th><th>∑ Future-KL</th><th>ΔNLL معیار مرجع بهینه</th><th>ΔNLL H2O</th><th class="tip" title="نرخ بازیابی معیار (Evidence Recall): سهمِ توکن‌های بازهٔ معیار که سیاست در بودجهٔ KV نگه داشته؛ به‌صورت میانگین روی رکوردهای دارای بازهٔ معیار.">نرخ بازیابی معیار</th></tr>
      <tr v-for="c in evalRes.categories" :key="c.category">
        <td>{{ c.category }}</td><td>{{ c.n_samples }}</td><td>{{ c.mean_N }}</td>
        <td class="mono">{{ c.future_kl_sum_mean }}</td><td class="mono">{{ c.oracle_dnll_mean }}</td>
        <td class="mono">{{ c.h2o_dnll_mean }}</td>
        <td class="mono">{{ c.evidence_recall_mean != null ? c.evidence_recall_mean : '—' }}</td>
      </tr>
    </table>
    <details>
      <summary class="small">جزئیات رکوردها</summary>
      <table class="tt">
        <tr><th>idx</th><th>دسته</th><th>N</th><th>oracle ΔNLL</th><th>h2o ΔNLL</th><th>random ΔNLL</th><th class="tip" title="نرخ بازیابی معیار (Evidence Recall) این رکورد.">نرخ بازیابی معیار</th><th class="tip" title="آیا متنِ ورودی حاویِ بازهٔ معیارِ شناخته‌شده است (معتبر بودنِ رکورد برای سنجشِ نرخ بازیابی معیار)؟">بازهٔ معیار در متن؟</th></tr>
        <tr v-for="row in evalRes.rows" :key="row.idx">
          <td>{{ row.idx }}</td><td>{{ row.category }}</td><td>{{ row.N }}</td>
          <template v-if="row.deltas">
            <td class="mono">{{ row.deltas.oracle?.toFixed(4) }}</td>
            <td class="mono">{{ row.deltas.h2o?.toFixed(4) }}</td>
            <td class="mono">{{ row.deltas.random?.toFixed(4) }}</td>
            <td class="mono">{{ row.evidence_recall ?? '—' }}</td>
            <td>{{ row.gold_in_prompt ? '✔' : '—' }}</td>
          </template>
          <td v-else class="warn" colspan="4">{{ row.error }}</td>
        </tr>
      </table>
    </details>
  </div>
</template>
