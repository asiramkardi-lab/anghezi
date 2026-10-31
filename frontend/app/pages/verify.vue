<script setup lang="ts">
// تب تأیید — پورت بومی سه اسکریپت old/newSunnet/verification
// (sanity_check / multi_y_stability / cross_model_check) روی معیار مرجع canonical زنده.
// دو حالت: دسته‌ای روی سوئیت (چند نمونه + آزمون ویلکاکسون + تفکیک دسته) و تک‌نمونه.
import { reactive, ref } from 'vue';

const { get, post } = useApi();

interface JobState {
  busy: boolean;
  res: any;
  err: string;
  elapsed: number;
  jobId: string;
}
const mk = (): JobState => ({ busy: false, res: null, err: '', elapsed: 0, jobId: '' });

async function runJob(st: JobState, path: string, payload: any) {
  st.busy = true; st.err = ''; st.res = null; st.elapsed = 0;
  try {
    const { job_id } = await post(path, payload);
    st.jobId = job_id;
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      st.elapsed += 1.5;
      const j: any = await get(`/api/jobs/${job_id}`);
      if (j.status === 'done') { st.res = j.result; break; }
      if (j.status === 'error') { st.err = j.error || 'job failed'; break; }
    }
  } catch (e: any) {
    st.err = e?.message || String(e);
  } finally {
    st.busy = false;
  }
}

const models = ref<{ id: string }[]>([]);
const categories = ['synth_niah', 'synth_kv', 'qa_short', 'math_cot', 'mcq', 'qa_multidoc', 'multi_turn'];
onMounted(async () => { try { models.value = (await get('/api/models')).models.filter((m: any) => m.cached); } catch {} });

// ---------------- حالت دسته‌ای (سوئیت) ----------------
const S = reactive({
  model_id: 'google/gemma-3-4b-pt',
  category: 'synth_niah',
  n_items: 8,
  seed: 11,
  m: 24,
  max_tokens: 256,
  fraction: 0.2,
  model_a: 'google/gemma-3-4b-pt',
  model_b: 'google/gemma-3-4b-it',
  cross_raw: true,
});
const suiteParams = () => ({
  model_id: S.model_id, category: S.category, n_items: S.n_items, seed: S.seed,
  m: S.m, max_tokens: S.max_tokens,
});

const san = reactive(mk());
const sta = reactive(mk());
const cro = reactive(mk());
const tab = ref<'suite' | 'single'>('suite');

// ---------------- حالت تک‌نمونه‌ای ----------------
const Q = reactive({
  model_id: 'google/gemma-3-4b-pt',
  dataset: 'allenai/openbookqa',
  row_idx: 275 as number | null,
  m: 24,
  fraction: 0.2,
});
const qSan = reactive(mk());
const qSta = reactive(mk());
const qCro = reactive(mk());
const qForm = () => ({ ...Q, model_a: 'google/gemma-3-4b-pt', model_b: 'google/gemma-3-4b-it' });

// ---------------- نمایش ----------------
const fmt = (x: any, d = 4) => (x === null || x === undefined || Number.isNaN(x)) ? '—' : Number(x).toFixed(d);
const verdictMap: Record<string, { t: string, c: string }> = {
  strong: { t: 'سیگنال قوی ✓', c: 'green' },
  weak: { t: 'سیگنال ضعیف', c: 'purple' },
  none: { t: 'بدون سیگنال ✗', c: 'red' },
  stable: { t: 'پایدار نسبت به Y ✓', c: 'green' },
  moderate: { t: 'متوسط', c: 'purple' },
  'Y-dependent': { t: 'وابسته به Y ✗', c: 'red' },
  consistent: { t: 'سازگار بین‌مدلی ✓', c: 'green' },
  'partially consistent': { t: 'سازگاری نسبی', c: 'purple' },
  divergent: { t: 'واگرا ✗', c: 'red' },
};
const vbadge = (v: string) => verdictMap[v] || { t: v || '—', c: 'gray' };
const pbadge = (p: number | null) => p === null || p === undefined ? 'gray' : (p < 0.05 ? 'green' : 'gray');

function maxAbsDelta(rows: any[]) {
  let mx = 0.001;
  for (const r of rows) for (const k of ['delta_top', 'delta_random', 'delta_bottom'])
    if (typeof r[k] === 'number') mx = Math.max(mx, Math.abs(r[k]));
  return mx;
}
const okRows = (r: any) => (r?.rows || []).filter((x: any) => !x.error);
const errRows = (r: any) => (r?.rows || []).filter((x: any) => x.error);

function barColor(v: number) { return v > 0 ? 'var(--bad)' : 'var(--good)'; }
</script>

<template>
  <div dir="rtl">
    <h1>تأیید معیار مرجع بهینه (Verification)</h1>
    <p class="muted">
      سه آزمون <span class="mono">sanity_check</span> / <span class="mono">multi_y_stability</span> /
      <span class="mono">cross_model_check</span> به‌صورت بومی روی ارکل فیزیکی canonical
      (<span class="mono">imp = Σₖ KL(pₖ‖qₖ)</span>) بازنویسی شده‌اند.
      همه اعداد از logits واقعی محاسبه می‌شوند؛ هیچ عددی از فایل npz قدیمی خوانده نمی‌شود.
      حالت دسته‌ای روی سوئیت، دقیقاً معادل اسکریپت‌های قدیمی است: چند نمونه، آزمون
      <span class="tip" title="Wilcoxon signed-rank یک‌طرفه روی اختلاف ΔNLL بین دو کاوش (top در برابر random و…) — جایگزین ناپارامتری آزمون t جفتی.">ویلکاکسون جفتی</span>
      و تفکیک بر پایه دسته.
    </p>

    <div class="row" style="gap:8px;margin:10px 0 14px">
      <button class="btn" :class="{ primary: tab === 'suite' }" @click="tab = 'suite'">دسته‌ای روی سوئیت (توصیه‌شده)</button>
      <button class="btn" :class="{ primary: tab === 'single' }" @click="tab = 'single'">تک‌نمونه‌ای (دیتاست)</button>
    </div>

    <!-- ==================== حالت دسته‌ای ==================== -->
    <template v-if="tab === 'suite'">
      <div class="card">
        <div class="grid4">
          <label>مدل ارجاع
            <select v-model="S.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select>
          </label>
          <label>دسته سوئیت
            <select v-model="S.category"><option value="">همه دسته‌ها</option><option v-for="c in categories" :key="c" :value="c">{{ c }}</option></select>
          </label>
          <label class="tip" title="تعداد نمونه‌های تصادفی از سوئیت (با seed ثابت، انتخاب قطعی و تکرارپذیر است).">تعداد نمونه
            <input type="number" v-model.number="S.n_items" min="1" max="25" /></label>
          <label>seed <input type="number" v-model.number="S.seed" /></label>
          <label class="tip" title="افق m: طول دنباله مرجع که حذف‌ها روی NLL آن سنجیده می‌شود.">افق m
            <input type="number" v-model.number="S.m" min="4" max="96" /></label>
          <label class="tip" title="سقف توکن‌های بافت (prompt). سوئیت تا ۲هزار توکن دارد؛ ۲۵۶ سریع‌ترین انتخاب است.">سقف توکن بافت
            <input type="number" v-model.number="S.max_tokens" min="64" max="2048" step="64" /></label>
          <label class="tip" title="نسبت حذف گروهی (کاوش sanity): سهم توکن‌های top/random/bottom که هم‌زمان حذف می‌شوند.">نسبت حذف
            <input type="range" min="0.05" max="0.5" step="0.05" v-model.number="S.fraction" />
            <span class="mono">{{ Math.round(S.fraction * 100) }}٪</span></label>
          <div></div>
        </div>
      </div>

      <div class="grid2">
        <!-- ۱) sanity دسته‌ای -->
        <div class="card">
          <h3>۱) حذف گروهی — چند نمونه‌ای
            <span v-if="san.res?.verdict" class="badge" :class="vbadge(san.res.verdict).c">{{ vbadge(san.res.verdict).t }}</span>
          </h3>
          <p class="small muted">
            برای هر نمونه، <b>{{ Math.round(S.fraction * 100) }}٪</b> توکن‌ها بر پایه اهمیتِ مرجع حذف می‌شوند
            (top / تصادفی / bottom؛ ۴ توکن اول محافظت‌شده). انتظار از یک معیار سالم:
            <span class="mono">ΔNLL(top) ≫ ΔNLL(random) ≳ ΔNLL(bottom)</span>.
          </p>
          <button class="btn primary" :disabled="san.busy" @click="runJob(san, '/api/verify/sanity-suite', { ...suiteParams(), fraction: S.fraction })">
            {{ san.busy ? `در حال اجرا… ${san.elapsed.toFixed(0)}s` : '▶ اجرای دسته‌ای' }}
          </button>
          <div v-if="san.err" class="errorbox small">{{ san.err }}</div>

          <template v-if="san.res && !san.res.error">
            <div class="flexwrap" style="margin:10px 0">
              <span class="stat"><b class="mono">{{ fmt(san.res.top?.mean) }}</b> میانگین ΔNLL top</span>
              <span class="stat"><b class="mono">{{ fmt(san.res.random?.mean) }}</b> random</span>
              <span class="stat"><b class="mono">{{ fmt(san.res.bottom?.mean) }}</b> bottom</span>
              <span class="stat muted small">n={{ okRows(san.res).length }} · m={{ san.res.rows?.[0]?.N ? 'N≤' + Math.max(...san.res.rows.map((r:any)=>r.N||0)) : '—' }}</span>
            </div>

            <p class="small"><b>آزمون‌های ویلکاکسون جفتی (H₁: بزرگ‌تر)</b></p>
            <table class="tt">
              <tr><th>جفت</th><th>میانگین اختلاف</th><th>شمار برتری</th><th>p-value</th></tr>
              <tr v-for="(v, k) in san.res.pairs" :key="k">
                <td class="mono">{{ k }}</td>
                <td class="mono">{{ fmt(v.mean_diff) }}</td>
                <td class="mono">{{ v.wins }}/{{ v.n }}</td>
                <td><span class="badge" :class="pbadge(v.wilcoxon_p_greater)">{{ v.wilcoxon_p_greater ?? '—' }}</span></td>
              </tr>
            </table>

            <p class="small" style="margin-top:10px"><b>تفکیک دسته</b></p>
            <table class="tt">
              <tr><th>دسته</th><th>n</th><th>top</th><th>random</th><th>bottom</th></tr>
              <tr v-for="(v, k) in san.res.per_category" :key="k">
                <td class="mono">{{ k }}</td><td class="mono">{{ v.n }}</td>
                <td class="mono">{{ fmt(v.mean_top) }}</td><td class="mono">{{ fmt(v.mean_random) }}</td><td class="mono">{{ fmt(v.mean_bottom) }}</td>
              </tr>
            </table>

            <details style="margin-top:10px">
              <summary class="small">ردیف‌های نمونه‌به‌نمو</summary>
              <div class="scroll-x">
                <table class="tt">
                  <tr><th>idx</th><th>دسته</th><th>N</th><th>Δtop</th><th>Δrandom</th><th>Δbottom</th></tr>
                  <tr v-for="r in san.res.rows" :key="r.idx">
                    <td class="mono">{{ r.idx }}</td><td class="mono">{{ r.category }}</td><td class="mono">{{ r.N ?? '—' }}</td>
                    <template v-if="!r.error">
                      <td class="mono" :style="{ color: r.delta_top > 0 ? 'var(--bad)' : 'var(--good)' }">{{ fmt(r.delta_top) }}</td>
                      <td class="mono">{{ fmt(r.delta_random) }}</td><td class="mono">{{ fmt(r.delta_bottom) }}</td>
                    </template>
                    <td v-else colspan="3" class="small" style="color:var(--bad)">{{ r.error }}</td>
                  </tr>
                </table>
              </div>
            </details>

            <div v-if="okRows(san.res).length" style="margin-top:10px">
              <p class="small"><b>ΔNLL هر نمونه</b> <span class="muted">(قرمز = بدتر شدن NLL)</span></p>
              <div class="bars">
                <div v-for="r in okRows(san.res)" :key="r.idx" class="polrow">
                  <span class="mono" style="width:70px">#{{ r.idx }} {{ r.category.replace('synth_', '') }}</span>
                  <div class="track" style="flex:1"><div class="fill" :style="{ width: (Math.abs(r.delta_top) / maxAbsDelta(san.res.rows) * 100) + '%', background: barColor(r.delta_top) }" /></div>
                  <div class="track" style="flex:1"><div class="fill" :style="{ width: (Math.abs(r.delta_random) / maxAbsDelta(san.res.rows) * 100) + '%', background: barColor(r.delta_random) }" /></div>
                  <div class="track" style="flex:1"><div class="fill" :style="{ width: (Math.abs(r.delta_bottom) / maxAbsDelta(san.res.rows) * 100) + '%', background: barColor(r.delta_bottom) }" /></div>
                </div>
              </div>
            </div>
          </template>
        </div>

        <!-- ۲) پایداری multi-Y دسته‌ای -->
        <div class="card">
          <h3>۲) پایداری نسبت به دنباله مرجع Y — چند نمونه‌ای
            <span v-if="sta.res?.verdict" class="badge" :class="vbadge(sta.res.verdict).c">{{ vbadge(sta.res.verdict).t }}</span>
          </h3>
          <p class="small muted">
            رتبه‌بندی اهمیت تحت سه دنباله مرجع — greedy / نمونه‌برداری‌شده (d=۰٫۸) / طلایی (پاسخ واقعی سوئیت) —
            باید همسان بماند (Spearman میانگین &gt; ۰٫۷ = پایدار).
          </p>
          <button class="btn primary" :disabled="sta.busy" @click="runJob(sta, '/api/verify/stability-suite', suiteParams())">
            {{ sta.busy ? `در حال اجرا… ${sta.elapsed.toFixed(0)}s` : '▶ اجرای دسته‌ای' }}
          </button>
          <div v-if="sta.err" class="errorbox small">{{ sta.err }}</div>

          <template v-if="sta.res && !sta.res.error">
            <table class="tt" style="margin-top:10px">
              <tr><th>جفت Y</th><th>Spearman میانگین</th><th>Jaccard.top20</th><th>کمینه ρ</th><th>n</th></tr>
              <tr v-for="(v, k) in sta.res.summary" :key="k">
                <td class="mono">{{ k }}</td>
                <td><span class="badge" :class="v.mean_rho > 0.7 ? 'green' : v.mean_rho < 0.4 ? 'red' : 'purple'">{{ fmt(v.mean_rho) }}</span></td>
                <td class="mono">{{ fmt(v.mean_jaccard_top20) }}</td>
                <td class="mono">{{ fmt(v.min_rho) }}</td><td class="mono">{{ v.n }}</td>
              </tr>
            </table>
            <details style="margin-top:10px">
              <summary class="small">ردیف‌های نمونه‌به‌نمونه (ρ هر جفت)</summary>
              <div class="scroll-x">
                <table class="tt">
                  <tr><th>idx</th><th>دسته</th><th>N</th><th>ρ greedy/sample</th><th>ρ greedy/gold</th><th>ρ sample/gold</th></tr>
                  <tr v-for="r in sta.res.rows" :key="r.idx">
                    <td class="mono">{{ r.idx }}</td><td class="mono">{{ r.category }}</td><td class="mono">{{ r.N ?? '—' }}</td>
                    <template v-if="!r.error">
                      <td class="mono">{{ fmt(r.rho_greedy_sampled) }}</td>
                      <td class="mono">{{ fmt(r.rho_greedy_gold ?? r.rho_greedy_sampled) }}</td>
                      <td class="mono">{{ fmt(r.rho_sampled_gold ?? '—') }}</td>
                    </template>
                    <td v-else colspan="3" class="small" style="color:var(--bad)">{{ r.error }}</td>
                  </tr>
                </table>
              </div>
            </details>
          </template>
        </div>

        <!-- ۳) بین‌مدلی دسته‌ای -->
        <div class="card" style="grid-column: span 2">
          <h3>۳) سازگاری بین‌مدلی — چند نمونه‌ای
            <span v-if="cro.res?.verdict" class="badge" :class="vbadge(cro.res.verdict).c">{{ vbadge(cro.res.verdict).t }}</span>
          </h3>
          <p class="small muted">
            همان ورودی‌ها (کدهای توکن یکسان) روی دو مدل; همسانی رتبه‌بندی اهمیتِ مرجع (اسپیرمن و ژاکارد top-20%).
            دو فاز جدا بارگذاری/آزادسازی حافظه تا OOM رخ ندهد.
          </p>
          <div class="row2" style="max-width:900px">
            <label>مدل A <select v-model="S.model_a"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
            <label>مدل B <select v-model="S.model_b"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
          </div>
          <label class="small" style="display:flex;align-items:center;gap:6px;margin:8px 0">
            <input type="checkbox" v-model="S.cross_raw" style="width:auto">
            توکنیزاسیون متن‌خام (بدون تمپلیت چت) — برای مدل‌هایی با تمپلیت متفاوت (مثل pt/it) لازم است
          </label>
          <button class="btn primary" :disabled="cro.busy" @click="runJob(cro, '/api/verify/cross-model-suite', { ...suiteParams(), m: 16, max_tokens: Math.min(S.max_tokens, 512), model_a: S.model_a, model_b: S.model_b, raw_text: S.cross_raw })">
            {{ cro.busy ? `در حال اجرا… ${cro.elapsed.toFixed(0)}s` : '▶ اجرای دسته‌ای' }}
          </button>
          <div v-if="cro.err" class="errorbox small">{{ cro.err }}</div>

          <template v-if="cro.res && !cro.res.error">
            <div class="flexwrap" style="margin:10px 0">
              <span class="stat"><b class="mono">{{ fmt(cro.res.summary?.mean_rho) }}</b> اسپیرمن میانگین</span>
              <span class="stat"><b class="mono">{{ fmt(cro.res.summary?.mean_jaccard_top20) }}</b> ژاکارد میانگین</span>
              <span class="stat"><b class="mono">{{ fmt(cro.res.summary?.min_rho) }} … {{ fmt(cro.res.summary?.max_rho) }}</b> بازه ρ</span>
              <span class="stat muted small">{{ cro.res.model_b }} vs {{ cro.res.model_a }} · tokenizer match={{ cro.res.tokenizer_vocab_match }} · {{ cro.res.tokenization === 'raw_text' ? 'متن‌خام' : 'تمپلیت چت' }}</span>
              <span v-if="errRows(cro.res).length" class="badge gray">{{ errRows(cro.res).length }} نمونه رد شد (توکنیزاسیون متفاوت)</span>
            </div>
            <div class="scroll-x">
              <table class="tt">
                <tr><th>idx</th><th>N</th><th>ρ</th><th>p</th><th>ژاکارد top-20%</th></tr>
                <tr v-for="r in cro.res.rows" :key="r.idx">
                  <td class="mono">{{ r.idx }}</td>
                  <template v-if="!r.error">
                    <td class="mono">{{ r.N }}</td>
                    <td><span class="badge" :class="r.rho > 0.7 ? 'green' : r.rho > 0.3 ? 'purple' : 'red'">{{ fmt(r.rho) }}</span></td>
                    <td class="mono">{{ r.p }}</td><td class="mono">{{ fmt(r.jaccard_top20) }}</td>
                  </template>
                  <td v-else colspan="3" class="small" style="color:var(--bad)">{{ r.error }}</td>
                </tr>
              </table>
            </div>
          </template>
        </div>
      </div>
    </template>

    <!-- ==================== حالت تک‌نمونه ==================== -->
    <template v-else>
      <div class="card">
        <div class="grid4">
          <label>مدل <select v-model="Q.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
          <label>دیتاست <input v-model="Q.dataset" /></label>
          <label>ردیف <input type="number" v-model.number="Q.row_idx" /></label>
          <label>افق m <input type="number" v-model.number="Q.m" min="4" max="256" /></label>
        </div>
      </div>
      <div class="grid2" style="margin-top:10px">
        <div class="card">
          <h3>حذف گروهی (تک‌نمونه)</h3>
          <button class="btn" :disabled="qSan.busy" @click="runJob(qSan, '/api/verify/sanity', { ...qForm(), fraction: Q.fraction })">
            {{ qSan.busy ? `…${qSan.elapsed.toFixed(0)}s` : '▶ اجرا' }}</button>
          <div v-if="qSan.err" class="errorbox small">{{ qSan.err }}</div>
          <template v-if="qSan.res">
            <p class="small muted">N={{ qSan.res.N }} · nll_ref={{ qSan.res.nll_ref }}</p>
            <div v-for="p in qSan.res.probes" :key="p.probe" class="polrow">
              <span class="mono" style="width:110px">{{ p.probe }}</span>
              <div class="track" style="flex:1"><div class="fill" :style="{ width: (Math.abs(p.delta_nll) / Math.max(0.001, ...qSan.res.probes.map((x:any)=>Math.abs(x.delta_nll))) * 100) + '%', background: p.delta_nll > 0 ? 'var(--bad)' : 'var(--good)' }" /></div>
              <span class="mono">Δ{{ p.delta_nll?.toFixed(4) }}</span>
            </div>
          </template>
        </div>
        <div class="card">
          <h3>پایداری Y (تک‌نمونه)</h3>
          <button class="btn" :disabled="qSta.busy" @click="runJob(qSta, '/api/verify/stability', qForm())">
            {{ qSta.busy ? `…${qSta.elapsed.toFixed(0)}s` : '▶ اجرا' }}</button>
          <div v-if="qSta.err" class="errorbox small">{{ qSta.err }}</div>
          <table v-if="qSta.res" class="tt" style="margin-top:8px">
            <tr><th>جفت</th><th>اسپیرمن</th><th>ژاکارد</th></tr>
            <tr v-for="p in qSta.res.pairs" :key="p.pair"><td class="mono">{{ p.pair }}</td><td class="mono">{{ p.spearman }}</td><td class="mono">{{ p.jaccard_top20 }}</td></tr>
          </table>
        </div>
        <div class="card" style="grid-column: span 2">
          <h3>بین‌مدل (تک‌نمونه)</h3>
          <button class="btn" :disabled="qCro.busy" @click="runJob(qCro, '/api/verify/cross-model', qForm())">
            {{ qCro.busy ? `…${qCro.elapsed.toFixed(0)}s` : '▶ اجرا' }}</button>
          <div v-if="qCro.err" class="errorbox small">{{ qCro.err }}</div>
          <div v-if="qCro.res" class="flexwrap" style="margin-top:8px">
            <span class="stat"><b class="mono">{{ qCro.res.spearman }}</b> اسپیرمن</span>
            <span class="stat"><b class="mono">{{ qCro.res.jaccard_top20 }}</b> ژاکارد</span>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.bars { display: flex; flex-direction: column; gap: 4px; }
</style>
