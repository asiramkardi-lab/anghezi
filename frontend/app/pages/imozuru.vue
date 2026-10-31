<script setup lang="ts">
/** تحقیق عمیق Imozuru — پورت‌شده از myTest ImozuruDeepResearchTab (دادهٔ ثابت) + اجرای زندهٔ /api/deep-research */
import { IMOZURU_CITATIONS, IMOZURU_EXTRACTS, IMOZURU_SUBAGENTS, IMOZURU_CONCEPTS } from '~/data/imozuru'

const { get } = useApi()
const { run } = useJob()

const tab = ref<'papers' | 'extracts' | 'subagents' | 'concepts' | 'live'>('papers')
const paperFilter = ref('')
const extractFilter = ref('')
const langFa = ref(true)

// --- live deep-research ---
const models = ref<{ id: string }[]>([])
const liveForm = reactive({
  model_id: 'google/gemma-3-1b-pt',
  datasetsText: 'allenai/openbookqa, google/gsm8k, hellaswag',
  n_samples: 3,
  frac: 0.2,
  m: 12,
})
const liveBusy = ref(false)
const liveErr = ref('')
const live = ref<any>(null)

onMounted(async () => {
  try {
    models.value = (await get('/api/models')).models
    if (models.value.length) liveForm.model_id = models.value[0].id
  } catch {}
})

async function runLive() {
  liveBusy.value = true; liveErr.value = ''
  try {
    const datasets = liveForm.datasetsText.split(',').map((s) => s.trim()).filter(Boolean)
    live.value = (await run<any>('/api/deep-research/run', { ...liveForm, datasets })).result
  } catch (e: any) { liveErr.value = e.message || String(e) } finally { liveBusy.value = false }
}

const paperById = (id: string) => IMOZURU_CITATIONS.find((p) => p.id === id)
const shownPapers = computed(() =>
  IMOZURU_CITATIONS.filter((p) => !paperFilter.value || p.title.toLowerCase().includes(paperFilter.value.toLowerCase()) || p.authors.join(' ').toLowerCase().includes(paperFilter.value.toLowerCase())))
const shownExtracts = computed(() =>
  IMOZURU_EXTRACTS.filter((e) => !extractFilter.value || e.claimId.toLowerCase().includes(extractFilter.value.toLowerCase()) || e.claimSummaryFa.includes(extractFilter.value)))
</script>

<template>
  <h1>تحقیق عمیق Imozuru <span class="ltr muted" style="font-weight:400">(Adversarial Literature Mining)</span></h1>
  <p class="muted">
    استخراج نقل‌قول‌های مستقیم (verbatim) از مقالات پایه، تحلیل ادعاهای آن‌ها در برابر یافته‌های F1..F13 ما،
    و دو زیرعامل مخالف‌نویس (Subagents) که فرضیه‌ها را به چالش می‌کشند. تب آخر، گزارش زندهٔ deep-research را با
   benchmarks واقعی روی چند دیتاست تولید می‌کند.
  </p>

  <div class="flexwrap" style="margin-bottom:14px">
    <button class="chip" :class="{ on: tab === 'papers' }" @click="tab = 'papers'">مقالات ({{ IMOZURU_CITATIONS.length }})</button>
    <button class="chip" :class="{ on: tab === 'extracts' }" @click="tab = 'extracts'">نقل‌قول‌ها ({{ IMOZURU_EXTRACTS.length }})</button>
    <button class="chip" :class="{ on: tab === 'subagents' }" @click="tab = 'subagents'">زیرعامل‌های مخالف ({{ IMOZURU_SUBAGENTS.length }})</button>
    <button class="chip" :class="{ on: tab === 'concepts' }" @click="tab = 'concepts'">گراف مفاهیم ({{ IMOZURU_CONCEPTS.length }})</button>
    <button class="chip" :class="{ on: tab === 'live' }" @click="tab = 'live'">گزارش زنده</button>
  </div>

  <!-- Papers -->
  <template v-if="tab === 'papers'">
    <div class="field" style="margin-bottom:12px"><input v-model="paperFilter" placeholder="فیلتر عنوان/نویسنده…" style="width:280px"></div>
    <div v-for="p in shownPapers" :key="p.id" class="card" style="margin-bottom:10px">
      <div class="row" style="justify-content:space-between">
        <b class="ltr">{{ p.title }}</b>
        <span class="pill ltr">{{ p.venue }}</span>
      </div>
      <div class="small muted ltr">{{ p.authors.slice(0, 5).join(', ') }}{{ p.authors.length > 5 ? ' et al.' : '' }} · arXiv:<a class="ltr linkbtn" :href="p.url" target="_blank" rel="noopener">{{ p.arxivId }}</a></div>
      <p class="small" style="margin-top:6px"><b>مشارکت محوری: </b>{{ langFa ? p.coreContributionFa : p.coreContributionEn }}</p>
      <p class="small" style="color:var(--accent2)"><b>اهمیت برای Future-KL: </b>{{ p.significanceForFutureKl }}</p>
    </div>
  </template>

  <!-- Extracts -->
  <template v-if="tab === 'extracts'">
    <div class="row" style="margin-bottom:12px">
      <div class="field" style="margin:0"><input v-model="extractFilter" placeholder="فیلتر با شناسهٔ یافته (مثلاً F2)…" style="width:260px"></div>
      <button class="chip" @click="langFa = !langFa">{{ langFa ? 'نمایش متن انگلیسی نقل‌قول' : 'نمایش فارسی' }}</button>
    </div>
    <div v-for="e in shownExtracts" :key="e.id" class="card" style="margin-bottom:10px">
      <div class="row" style="justify-content:space-between">
        <span class="pill">{{ e.claimId }}</span>
        <span class="small muted ltr">{{ paperById(e.paperId)?.title?.slice(0, 60) }}… · {{ e.section }}</span>
      </div>
      <blockquote class="ltr quote">{{ e.verbatimQuote }}</blockquote>
      <p class="small"><b>ادعا: </b>{{ langFa ? e.claimSummaryFa : e.claimSummaryEn }}</p>
      <p class="small" style="color:var(--warn)"><b>معیار بعدی (Vine): </b>{{ e.imozuruVineLead }}</p>
    </div>
  </template>

  <!-- Subagents -->
  <template v-if="tab === 'subagents'">
    <div class="grid cols-2">
      <div v-for="s in IMOZURU_SUBAGENTS" :key="s.id" class="card">
        <div class="row"><span style="font-size:22px">{{ s.avatarIcon }}</span><b>{{ langFa ? s.nameFa : s.nameEn }}</b></div>
        <p class="small ltr" style="color:var(--accent)"><i>{{ s.stance }}</i></p>
        <p class="small" style="margin:8px 0"><b>فرضیه: </b>{{ langFa ? s.hypothesisFa : s.hypothesisEn }}</p>
        <b class="small">شواهد:</b>
        <ul class="small"><li v-for="(ev, i) in (langFa ? s.evidencePointsFa : s.evidencePointsEn)" :key="i">{{ ev }}</li></ul>
        <b class="small" style="color:var(--bad)">پاسخ‌های مخالف:</b>
        <ul class="small"><li v-for="(c, i) in (langFa ? s.counterArgumentsFa : s.counterArgumentsEn)" :key="i">{{ c }}</li></ul>
        <div class="alert small" style="margin-top:8px"><b style="color:var(--good)">حکم نهایی: </b>{{ langFa ? s.resolutionVerdictFa : s.resolutionVerdictEn }}</div>
      </div>
    </div>
  </template>

  <!-- Concepts -->
  <template v-if="tab === 'concepts'">
    <div class="grid cols-2">
      <div v-for="c in IMOZURU_CONCEPTS" :key="c.id" class="card">
        <div class="row" style="justify-content:space-between">
          <b>{{ c.termFa }} <span class="muted ltr" style="font-weight:400">({{ c.termEn }})</span></b>
          <span class="pill">{{ c.category }}</span>
        </div>
        <p class="small" style="margin-top:6px">{{ langFa ? c.definitionFa : c.definitionEn }}</p>
        <p class="small muted ltr" style="margin-top:4px">مقالهٔ مبدأ: {{ paperById(c.originPaperId)?.title || c.originPaperId }} · {{ c.keyResearchers.join(', ') }}</p>
      </div>
    </div>
  </template>

  <!-- Live deep research -->
  <template v-if="tab === 'live'">
    <div class="card" style="margin-bottom:16px">
      <h3>گزارش زندهٔ Deep-Research (اندازه‌گیری واقعی)</h3>
      <p class="small muted">اوراکل واقعی Future-KL را روی چند دیتاست هم‌زمان اجرا و تجمیع می‌کند — <span class="ltr">/api/deep-research/run</span>.</p>
      <div class="grid cols-2" style="margin:10px 0">
        <label>مدل <select v-model="liveForm.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
        <label>دیتاست‌ها (با کاما) <input v-model="liveForm.datasetsText" class="ltr" style="width:100%"></label>
        <label>نمونه به ازای دیتاست <input v-model.number="liveForm.n_samples" type="number" min="1" max="8"></label>
        <label>بودجه frac <input v-model.number="liveForm.frac" type="number" min="0.05" max="0.9" step="0.05"></label>
        <label>افق m <input v-model.number="liveForm.m" type="number" min="1" max="64"></label>
      </div>
      <button class="btn" :disabled="liveBusy" @click="runLive">{{ liveBusy ? 'در حال اجرای چنددیتاسته…' : '▶ اجرای گزارش زنده' }}</button>
      <div v-if="liveErr" class="errorbox" style="margin-top:8px">{{ liveErr }}</div>
    </div>

    <template v-if="live">
      <div class="card">
        <h3 class="ltr">{{ live.model_id }}</h3>
        <p class="small muted">{{ live.note_fa }}</p>
        <table v-if="live.datasets?.length" class="tbl" style="margin-top:10px">
          <tr><th>دیتاست</th><th>n</th><th>ΔNLL اوراکل ↓</th><th>ΔNLL تصادفی ↓</th><th>KL افقِ اول ↓</th><th>KL افقِ آخر ↓</th></tr>
          <tr v-for="d in live.datasets" :key="d.dataset">
            <td class="mono ltr">{{ d.dataset }}</td>
            <template v-if="d.error"><td :colspan="5" class="small" style="color:var(--bad)">{{ d.error }}</td></template>
            <template v-else>
              <td class="mono">{{ d.n }}</td>
              <td class="mono">{{ d.oracle_dnll_mean != null ? Number(d.oracle_dnll_mean).toFixed(4) : '—' }}</td>
              <td class="mono">{{ d.random_dnll_mean != null ? Number(d.random_dnll_mean).toFixed(4) : '—' }}</td>
              <td class="mono">{{ d.horizon_kl_head != null ? Number(d.horizon_kl_head).toFixed(4) : '—' }}</td>
              <td class="mono">{{ d.horizon_kl_tail != null ? Number(d.horizon_kl_tail).toFixed(4) : '—' }}</td>
            </template>
          </tr>
        </table>
      </div>
    </template>
  </template>
</template>

<style scoped>
.quote {
  border-inline-start: 3px solid var(--accent2); margin: 8px 0; padding: 8px 12px;
  background: rgba(0, 0, 0, 0.22); border-radius: 6px; font-size: 12px; line-height: 1.7; color: var(--muted, #aab);
}
</style>
