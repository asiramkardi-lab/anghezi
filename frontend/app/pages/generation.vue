<script setup lang="ts">
const { get, post } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])
onMounted(async () => { try { models.value = (await get('/api/models')).models } catch {} })

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  prompt: 'The capital of France is',
  policy: 'oracle',
  frac: 0.2,
  gen_len: 24,
})
const single = ref<any>(null); const sweep = ref<any>(null)
const sBusy = ref(false); const swBusy = ref(false); const err = ref('')

async function runSingle() {
  sBusy.value = true; err.value = ''
  try { single.value = await post('/api/generate', { ...form }) } catch (e: any) { err.value = e.message || String(e) } finally { sBusy.value = false }
}
async function runSweep() {
  swBusy.value = true; err.value = ''
  try { sweep.value = await post('/api/generate/sweep', { ...form, budgets: [0.1, 0.2, 0.3, 0.5], policies: ['oracle', 'h2o', 'streaming', 'position', 'random'] }) }
  catch (e: any) { err.value = e.message || String(e) } finally { swBusy.value = false }
}
</script>

<template>
  <h1>تب ۴ دمو — تولید واقعی با/بی اعمال سیاست eviction</h1>
  <p class="muted">مرجع = تولید greedy با کل بافت؛ زیر سیاست = ماسک‌کردن اجرای واقعی. مقایسه بر مبنای CE واقعی و
    <span class="tip" title="نرخ توافق (Token Agreement): سهمِ توکن‌های دنبالهٔ تولیدشده زیرِ سیاست که بایت‌به‌بایت با دنبالهٔ مرجع یکسان‌اند — یعنی تا چه حدی دنبالهٔ ماسک‌شده مثل حالت کامل ادامه می‌یابد.">نرخِ توافقِ توکن</span>.</p>

  <div class="card">
    <div class="grid4">
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>پرامپت <input v-model="form.prompt" /></label>
      <label>سیاست <select v-model="form.policy"><option value="oracle">oracle</option><option value="h2o">h2o</option><option value="streaming">streaming</option><option value="position">position</option><option value="random">random</option></select></label>
      <label>frac <input type="number" step="0.05" v-model.number="form.frac" /></label>
    </div>
    <button class="btn" :disabled="sBusy" @click="runSingle">یک اجرا</button>
    <button class="btn" :disabled="swBusy" @click="runSweep">{{ swBusy ? 'در حال کاوش…' : '▶ کاوش پارامتری: همه × بودجه‌ها' }}</button>
    <span class="muted small">gen_len = {{ form.gen_len }}</span>
  </div>
  <div v-if="err" class="card warn">{{ err }}</div>

  <div v-if="single" class="grid2">
    <div class="card">
      <h3>مرجع (full-context)</h3>
      <p class="mono answer">{{ single.ref_full }}</p>
      <p class="small muted">CE = <span class="mono">{{ single.cross_entropy_full?.toFixed(4) }}</span> · توکن‌ها: <span class="mono small">{{ single.ref_tokens.join(' ') }}</span></p>
    </div>
    <div class="card">
      <h3>زیر سیاست «{{ single.policy }}» (frac {{ single.frac }})</h3>
      <p class="mono answer">{{ single.budget_full }}</p>
      <p class="small"> نرخ توافق = <b class="mono">{{ (single.agreement * 100).toFixed(0) }}%</b> ({{ single.budget_k }} توکن نگه‌داشته از {{ single.N }}) · CE تحت مدل کامل = <span class="mono">{{ single.cross_entropy_budgeted_under_full?.toFixed(4) }}</span></p>
      <p class="small muted">اولین واگرایی در توکن {{ single.first_divergence_at ?? '—' }} · latency {{ single.latency_s?.toFixed(3) }}s</p>
    </div>
  </div>

  <div v-if="sweep?.rows?.length" class="card">
    <h3 class="tip" title="نرخ توافق (Token Agreement) در هر ترکیب سیاست×بودجه — نسبتِ توکن‌های هم‌سان با دنبالهٔ مرجع.">کاوش پارامتری سیاست × بودجه — نرخ توافق با مرجع و CE واقعی</h3>
    <table class="tt">
      <tr><th>سیاست</th><th>بودجه</th><th>نرخ توافق</th><th>اولین واگرایی</th><th>CE (مدل کامل)</th><th>latency</th></tr>
      <tr v-for="r in sweep.rows" :key="r.policy + r.budget">
        <td>{{ r.policy }}</td><td class="mono">{{ Math.round(r.budget * 100) }}%</td>
        <td><b :style="{ color: r.agreement > 0.6 ? 'var(--good)' : r.agreement > 0.2 ? 'var(--warn)' : 'var(--bad)' }">{{ (r.agreement * 100).toFixed(0) }}%</b></td>
        <td class="mono">{{ r.first_divergence_at ?? '—' }}</td>
        <td class="mono">{{ r.ce_under_full?.toFixed(4) }}</td>
        <td class="mono">{{ r.latency_s?.toFixed(3) }}s</td>
      </tr>
    </table>
  </div>
</template>
