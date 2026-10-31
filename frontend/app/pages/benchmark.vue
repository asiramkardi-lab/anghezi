<script setup lang="ts">
const { get } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])
onMounted(async () => { try { models.value = (await get('/api/models')).models } catch {} })

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  dataset: 'allenai/openbookqa',
  split: 'test',
  n_samples: 4,
  frac: 0.2,
  m: 100,
})
const busy = ref(false); const err = ref(''); const res = ref<any>(null)

async function runBench() {
  busy.value = true; err.value = ''
  try { res.value = (await run<any>('/api/benchmark/run', { ...form })).result }
  catch (e: any) { err.value = e.message || String(e) } finally { busy.value = false }
}
const POL = ['oracle', 'h2o', 'position', 'streaming', 'random']
function forPol(p: string) { return res.value?.policy_aggregates?.find((x: any) => x.policy === p) }
</script>

<template>
  <h1 class="tip" title="محکزنی (Benchmark): اندازه‌گیریِ کمیِ سیاست‌های نگهداشت KV روی چند نمونهٔ واقعی دیتاست — میانگین/انحراف ΔNLL، هم‌پوشانی با معیار مرجع بهینه، منحنی Future-KL در افق، و نرخ بازیابی معیار.">تب ۲ دمو — محکزنی (Benchmark) روی چند نمونهٔ واقعی (آماره‌های حقیقی)</h1>
  <p class="muted">تجمیع واقعی معیار مرجع بهینه روی N نمونهٔ واقعی دیتاست: میانگین/انحراف ΔNLL هر سیاست، هم‌پوشانی با معیار مرجع بهینه، منحنی Future-KL در افق، و نرخ بازیابی معیار. (روش‌های SOTA مانند SnapKV/AdaKV/… در دمو شبیه‌سازی‌شده‌اند؛ اینجا فقط همان پنج سیاستِ واقعاً قابل‌محاسبه با اعداد حقیقی گزارش می‌شوند.)</p>

  <div class="card">
    <div class="grid4">
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>دیتاست <input v-model="form.dataset" /></label>
      <label>تعداد نمونه <input type="number" min="1" max="12" v-model.number="form.n_samples" /></label>
      <label class="tip" title="افق m: طولِ دنبالهٔ مرجعی که NLL/معیار مرجع بهینه روی آن اندازه‌گیری می‌شود. پیش‌فرض ۱۰۰؛ بیشینه واقعی = طول کانتکست منهای طول ورودی.">m <input type="number" v-model.number="form.m" min="4" max="4096" /></label>
    </div>
    <button class="btn" :disabled="busy" @click="runBench">{{ busy ? 'در حال محکزنی…' : '▶ اجرا' }}</button>
    <span v-if="res" class="muted small">{{ res.n_samples }} نمونه · {{ res.scheme }} · زمان کل {{ res.total_runtime_s }}s</span>
  </div>
  <div v-if="err" class="card warn">{{ err }}</div>

  <template v-if="res?.policy_aggregates?.length">
    <div class="grid2">
      <div class="card">
        <h3>ΔNLL میانگین (انحراف معیار) — پایین‌تر بهتر</h3>
        <div v-for="p in POL" :key="p" class="polrow">
          <span class="mono" style="width:90px">{{ p }}</span>
          <div class="track"><div class="fill" :style="{ width: Math.min(100, (forPol(p)?.delta_nll_mean ?? 0) * 25) + '%',
              background: p === 'oracle' ? 'var(--good)' : p === 'h2o' ? 'var(--warn)' : 'var(--accent)' }" /></div>
          <span class="mono">{{ forPol(p)?.delta_nll_mean?.toFixed(4) }}±{{ forPol(p)?.delta_nll_std?.toFixed(4) }}</span>
          <span class="muted small">overlap {{ ((forPol(p)?.overlap_oracle_mean || 0) * 100).toFixed(0) }}% · n={{ forPol(p)?.n }}</span>
        </div>
        <p class="small muted">نرخ بازیابی معیار (معیار مرجع بهینه) = {{ forPol('oracle')?.evidence_recall_mean != null ? (forPol('oracle').evidence_recall_mean * 100).toFixed(1) + '%' : '—' }}</p>
      </div>
      <div class="card">
        <h3>Future-KL میانگین در هر افق (m={{ res.m }})</h3>
        <div class="bars" style="height:90px; align-items:flex-end">
          <div v-for="(v, i) in res.per_horizon_kl_mean" :key="i" class="bar"
               :style="{ height: (6 + (v / Math.max(...res.per_horizon_kl_mean)) * 80) + 'px', width: 5 }"
               :title="`horizon ${i}: mean ${v}`" />
        </div>
        <p class="small muted">میانگین KL گام ۱ = {{ res.per_horizon_kl_mean?.[1]?.toFixed(3) }} → گام آخر = {{ res.per_horizon_kl_mean?.[res.per_horizon_kl_mean.length - 1]?.toFixed(3) }} (فروپاشی افق)</p>
      </div>
    </div>
    <div class="card">
      <h3>جزئیات هر نمونه</h3>
      <table class="tt">
        <tr><th>row</th><th>N</th><th>m_eff</th><th>nll_ref</th><th>مدت</th><th>oracle</th><th>h2o</th><th>random</th><th>overlap یاکول</th></tr>
        <tr v-for="s in res.samples" :key="s.row_idx">
          <td>{{ s.row_idx }}</td><td>{{ s.N }}</td><td>{{ s.m_eff }}</td>
          <td class="mono">{{ s.nll_ref?.toFixed(4) }}</td>
          <td class="mono">{{ s.runtime_s }}s</td>
          <td class="mono">{{ s.policies?.oracle?.delta_nll?.toFixed(4) }}</td>
          <td class="mono">{{ s.policies?.h2o?.delta_nll?.toFixed(4) }}</td>
          <td class="mono">{{ s.policies?.random?.delta_nll?.toFixed(4) }}</td>
          <td class="mono">{{ s.policies?.oracle?.overlap != null ? (s.policies.oracle.overlap * 100).toFixed(0) + '%' : '' }}</td>
        </tr>
      </table>
    </div>
  </template>
</template>
