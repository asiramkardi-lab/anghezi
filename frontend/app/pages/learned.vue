<script setup lang="ts">
// یادگیری اهمیت توکن: اوراکل Future-KL = معلم، مدل‌های یادگیری = شاگرد.
import { computed, onMounted, ref } from 'vue'

const { get, json } = useApi()
const { run } = useJob()

type LadderEntry = { name: string; kind: string; fa: string; en: string; params: number }
type Metrics = { spearman: number | null; kendall: number | null; recall_at_k: number | null; n: number }
type ModelCard = { metrics: Record<string, Metrics>; info?: any; coef?: Record<string, number>; importance?: Record<string, number> }

const ladder = ref<LadderEntry[]>([])
const features = ref<string[]>([])
const datasets = ref<any[]>([])
const models = ref<any[]>([])

// ---- dataset builder form
const dsSource = ref('suite')
const dsN = ref(10)
const dsM = ref(32)
const dsMaxTokens = ref(448)
const dsSeed = ref(7)
const building = ref(false)
const buildErr = ref('')

// ---- training form
const dsSel = ref('')
const epochs = ref(60)
const selected = ref<string[]>([])
const training = ref(false)
const trainErr = ref('')

// ---- detail view
const card = ref<any>(null)
const evalSplit = ref<'holdout' | 'val'>('holdout')
const previewModel = ref('linear')

const on = (n: string) => selected.value.includes(n)
const toggle = (n: string) => {
  selected.value = on(n) ? selected.value.filter((x) => x !== n) : [...selected.value, n]
}

async function refresh() {
  const [d, m] = await Promise.all([get('/api/learned/datasets'), get('/api/learned/models')])
  ladder.value = m.ladder || []
  features.value = m.features || []
  datasets.value = d.items || []
  models.value = m.items || []
  if (!dsSel.value && datasets.value.length) dsSel.value = datasets.value[0].id
  if (!selected.value.length) selected.value = ladder.value.map((l) => l.name)
  if (!card.value && models.value.length) await openModel(models.value[0].id)
}

async function buildDataset() {
  building.value = true; buildErr.value = ''
  try {
    const r = await run('/api/learned/dataset', {
      source: dsSource.value, n_items: dsN.value, m: dsM.value,
      max_tokens: dsMaxTokens.value, seed: dsSeed.value,
    })
    await refresh()
    if (r?.dataset_id) dsSel.value = r.dataset_id
  } catch (e: any) { buildErr.value = String(e?.message || e) } finally { building.value = false }
}

async function train() {
  training.value = true; trainErr.value = ''
  try {
    const r = await run('/api/learned/train', {
      dataset_id: dsSel.value, models: selected.value, epochs: epochs.value,
    })
    if (r?.model_id) { await refresh(); await openModel(r.model_id) }
  } catch (e: any) { trainErr.value = String(e?.message || e) } finally { training.value = false }
}

async function openModel(id: string) {
  try {
    card.value = await get(`/api/learned/models/${id}`)
    const names = Object.keys(card.value.models || {})
    if (names.length && !names.includes(previewModel.value)) previewModel.value = names[0]
    if (evalSplit.value === 'holdout' && !card.value.models?.[names[0]]?.metrics?.holdout) evalSplit.value = 'val'
  } catch { card.value = null }
}

async function removeModel(id: string) {
  await json(`/api/learned/models/${id}`, { method: 'DELETE' })
  if (card.value?.id === id) card.value = null
  await refresh()
}
async function removeDataset(id: string) {
  await json(`/api/learned/datasets/${id}`, { method: 'DELETE' })
  if (dsSel.value === id) dsSel.value = ''
  await refresh()
}

// ---- derived view helpers
const cardModels = computed<LadderEntry[]>(() =>
  ladder.value.filter((l) => card.value?.models?.[l.name]))

function mets(name: string): Partial<Metrics> {
  const m = card.value?.models?.[name]?.metrics || {}
  return m[evalSplit.value] || m.holdout || m.val || {}
}
const best = computed(() => {
  let b: { name: string; sp: number } | null = null
  for (const l of cardModels.value) {
    const sp = mets(l.name).spearman
    if (sp != null && (b === null || sp > b.sp)) b = { name: l.name, sp }
  }
  return b
})
const coefRows = computed(() => {
  const c = card.value?.models?.linear?.coef || {}
  return Object.entries(c).sort((a: any, b: any) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 10)
})
const impRows = computed(() => {
  const c = card.value?.models?.gbm?.importance || {}
  return Object.entries(c).sort((a: any, b: any) => b[1] - a[1]).slice(0, 10)
})
const preview = computed(() => card.value?.preview || null)
const previewOracle = computed(() => {
  const p = preview.value; if (!p) return []
  const mx = Math.max(...p.oracle, 1e-9)
  return p.oracle.map((v: number) => v / mx)
})
const previewPred = computed(() => {
  const p = preview.value
  return p?.preds?.[previewModel.value] || []
})
function overlap(kept: Set<number>, arr: number[], k: number) {
  const idx = arr.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1])
  return idx.filter((i) => kept.has(i)).length / Math.max(1, k)
}
const previewAgree = computed(() => {
  const o = previewOracle.value, p = previewPred.value
  if (!o.length || !p.length) return null
  const k = Math.max(1, Math.floor(o.length * 0.2))
  const mx = Math.max(...o, 1e-9)
  const kept = new Set(o.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]))
  return overlap(kept, p, k)
})
const fmt = (v: any) => (v == null ? '—' : Number(v).toFixed(3))
const pct = (v: number | null | undefined) => (v == null ? '—' : Math.round(v * 100) + '٪')
const when = (t: number) => new Date(t * 1000).toLocaleString('fa-IR', { hour: '2-digit' })

onMounted(refresh)
</script>

<template>
  <div>
    <h1 class="tip" title="اوراکل Future-KL (درون‌بینیِ حذفِ تک‌واحدی با دقتِ کامل) به‌عنوان معلم؛ مدل‌های یادگیری روی عددِ اهمیتِ هر توکن آموزش می‌بینند و روی پرامپت‌های ندیده ارزیابی می‌شوند.">
      یادگیریِ اهمیت توکن <span class="badge purple">اوراکل ← مدل</span>
    </h1>
    <p class="muted">
      به‌جای محاسبهٔ پرهزینهٔ اوراکل، یک نردبان از مدل‌های ساده تا پیچیده (رگرسیون ← درخت ← MLP ← GRU ← ترنسفورمر)
      روی <b>همان عددِ اهمیت</b> که اوراکل Future-KL می‌سنجد آموزش می‌بیند و روی پرامپت‌های <b>کاملاً ندیده</b>
      (تقسیم بر اساس پرامپت، نه توکن) با اسپیرمن و recall@k سنجیده می‌شود.
    </p>

    <div class="grid cols-2">
      <!-- ---------------- dataset builder ---------------- -->
      <div class="card">
        <h3>۱) ساختِ مجموعه‌داده (معلم)</h3>
        <p class="small muted">روی هر پرامپت، هم ویژگی‌های واقعی توکن‌ها و هم برچسبِ اوراکل (آینده‌KLِ حذف) اندازه‌گیری می‌شود.</p>
        <div class="row">
          <label class="field">منبع
            <select v-model="dsSource">
              <option value="suite">ساختگیِ suite (NIAH/تکرار/KV/فارسی)</option>
              <option value="dataset">دیتاست HF (openbookqa)</option>
            </select>
          </label>
          <label class="field">تعداد پرامپت <input v-model.number="dsN" type="number" min="4" max="64" /></label>
        </div>
        <div class="row">
          <label class="field">m تولید مرجع <input v-model.number="dsM" type="number" min="8" max="64" /></label>
          <label class="field">سقف توکن <input v-model.number="dsMaxTokens" type="number" min="128" max="1024" /></label>
          <label class="field">seed <input v-model.number="dsSeed" type="number" /></label>
        </div>
        <button class="btn" :disabled="building" @click="buildDataset">
          {{ building ? 'در حال اندازه‌گیری روی GPU…' : 'ساختِ مجموعه‌داده' }}
        </button>
        <div v-if="buildErr" class="errorbox">{{ buildErr }}</div>
        <template v-if="datasets.length">
          <h4 class="small muted" style="margin-top:14px">مجموعه‌داده‌های آماده</h4>
          <div v-for="d in datasets" :key="d.id" class="kv">
            <span>
              <code>{{ d.id }}</code>
              <span class="badge gray">{{ d.source }}</span>
              <span class="small muted">— {{ d.n_items }} پرامپت · {{ when(d.created) }}</span>
            </span>
            <button class="btn btn-xs" @click="removeDataset(d.id)">حذف</button>
          </div>
        </template>
      </div>

      <!-- ---------------- trainer ---------------- -->
      <div class="card">
        <h3>۲) آموزشِ نردبان (شاگرد‌ها)</h3>
        <div class="row">
          <label class="field">مجموعه‌داده
            <select v-model="dsSel">
              <option v-for="d in datasets" :key="d.id" :value="d.id">{{ d.id }} ({{ d.n_items }})</option>
            </select>
          </label>
          <label class="field">Epoch (مدل‌های عصبی) <input v-model.number="epochs" type="number" min="10" max="400" /></label>
        </div>
        <div class="cats" style="margin-bottom:10px">
          <button v-for="l in ladder" :key="l.name" class="pill" :class="{ active: on(l.name) }"
                  :title="l.en" @click="toggle(l.name)">{{ l.fa }}</button>
        </div>
        <button class="btn" :disabled="training || !dsSel || !selected.length" @click="train">
          {{ training ? 'در حال آموزش…' : 'آموزش و ارزیابی' }}
        </button>
        <div v-if="trainErr" class="errorbox" style="margin-top:8px">{{ trainErr }}</div>
        <div class="tip" style="margin-top:10px">
          مقیاسِ هدف: <code>log1p(dNLL / median)</code> و استانداردسازی با میانگین/انحرافِ <b>فقط=train</b>؛
          تبدیل‌ها یکنوا هستند، پس رتبه‌بندی (اسپیرمن) دست‌نخورده می‌ماند.
        </div>
      </div>
    </div>

    <!-- ---------------- ladder results ---------------- -->
    <div class="card" v-if="models.length">
      <h3>۳) نتایجِ نردبان روی پرامپت‌های ندیده</h3>
      <div class="row" style="align-items:center">
        <label class="field">مدل
          <select @change="openModel(($event.target as HTMLSelectElement).value)"
                  :value="card?.id || models[0]?.id">
            <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }} · {{ m.dataset_id }}</option>
          </select>
        </label>
        <div class="cats">
          <button class="pill" :class="{ active: evalSplit === 'holdout' }" @click="evalSplit = 'holdout'">holdout</button>
          <button class="pill" :class="{ active: evalSplit === 'val' }" @click="evalSplit = 'val'">val</button>
        </div>
        <button v-if="card" class="btn btn-xs" @click="removeModel(card.id)">حذفِ این مدل</button>
      </div>

      <div v-if="best" class="notice" style="margin:10px 0">
        بهترین شاگرد: <b>{{ ladder.find(l => l.name === best.name)?.fa }}</b>
        با اسپیرمنِ میانگینِ <b>{{ fmt(best.sp) }}</b> نسبت به اوراکل
        <span class="small muted">(نقطهٔ مرجع: روش‌های heuristic موجود ≈ ۰٫۲ تا ۰٫۴)</span>
      </div>

      <table class="tbl" v-if="card">
        <thead>
          <tr>
            <th>مدل</th><th class="tip" title="همبستگی رتبهٔ اسپیرمن بین اهمیتِ مدل و اهمیتِ اوراکل، میانگین روی پرامپت‌ها">اسپیرمن</th>
            <th class="tip" title="همبستگی رتبهٔ کاندال">کاندال</th>
            <th class="tip" title="کسرِ توکن‌های اوراکل-مهم که مدل هم در top-k خودش نگه داشته">recall@k</th>
            <th>پارامتر</th><th>یادداشت</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="l in cardModels" :key="l.name">
            <td>
              <button class="linkbtn" @click="previewModel = l.name">{{ l.fa }}</button>
              <span class="badge" :class="best?.name === l.name ? 'green' : 'gray'">{{ l.en }}</span>
            </td>
            <td>{{ fmt(mets(l.name).spearman) }}</td>
            <td>{{ fmt(mets(l.name).kendall) }}</td>
            <td>{{ pct(mets(l.name).recall_at_k) }}</td>
            <td class="small muted">{{ l.params < 0 ? 'درختی' : (l.params || '—') }}</td>
            <td class="small muted">
              <template v-if="card.models[l.name]?.info?.best_epoch != null">
                بهترین epoch {{ card.models[l.name].info.best_epoch }} · val {{ card.models[l.name].info.best_val_loss }}
              </template>
              <template v-if="card.models[l.name]?.info?.error">
                <span class="badge red">{{ card.models[l.name].info.error }}</span>
              </template>
            </td>
          </tr>
        </tbody>
      </table>

      <div class="grid cols-2" style="margin-top:14px">
        <div v-if="coefRows.length">
          <h4 class="small muted">وزنِ ویژگی‌ها (خطی، |ضریب| استانداردشده)</h4>
          <div v-for="[f, w] in coefRows" :key="f" class="polrow">
            <span class="small mono">{{ f }}</span>
            <div class="bar"><span :style="{ width: Math.min(100, Math.abs(w as number) * 100) + '%' }" /></div>
            <span class="small muted">{{ fmt(w) }}</span>
          </div>
        </div>
        <div v-if="impRows.length">
          <h4 class="small muted">اهمیتِ جابه‌جایی (permutation) درخت GBM</h4>
          <div v-for="[f, w] in impRows" :key="f" class="polrow">
            <span class="small mono">{{ f }}</span>
            <div class="bar"><span :style="{ width: Math.min(100, (w as number) * 400) + '%' }" /></div>
            <span class="small muted">{{ fmt(w) }}</span>
          </div>
        </div>
      </div>

      <!-- token preview: oracle vs selected model -->
      <div v-if="preview" style="margin-top:16px">
        <div class="row" style="align-items:center; justify-content:space-between">
          <h4 class="small muted">پیش‌نمایشِ توکن‌به‌توکن (پرامپتِ ندیده #{{ preview.item }}، N={{ preview.N }})</h4>
          <label class="field small">نمایشِ
            <select v-model="previewModel">
              <option v-for="l in cardModels" :key="l.name" :value="l.name">{{ l.fa }}</option>
            </select>
          </label>
        </div>
        <div class="bars" style="height:90px; align-items:flex-end; margin-bottom:4px">
          <i v-for="(v, i) in previewOracle" :key="'o' + i" class="bar" data-col :style="{ height: (v * 100) + '%' }"
             :title="'اوراکل توکن ' + i" />
        </div>
        <div class="bars" style="height:90px; align-items:flex-end">
          <i v-for="(v, i) in previewPred" :key="'p' + i" class="bar" data-col :style="{ height: (v * 100) + '%', opacity: .75 }"
             :title="'مدل ' + previewModel + ' توکن ' + i" />
        </div>
        <p class="small muted" style="margin-top:6px">
          ردیفِ بالا: اوراکل · ردیفِ پایین: <b>{{ ladder.find(l => l.name === previewModel)?.fa }}</b>
          (مقادیر نرمال‌شده) · تطابقِ top-20٪: <b>{{ pct(previewAgree) }}</b>
        </p>
      </div>
    </div>

    <div v-else class="card">
      <p class="muted">هنوز مدلی آموزش ندیده است. اول یک مجموعه‌داده بسازید، بعد نردبان را اجرا کنید.
        <span class="small">اولین آموزش روی GPU چند دقیقه طول می‌کشد (GRU و ترنسفورمر بیشتر).</span></p>
    </div>
  </div>
</template>

<style scoped>
.mono { font-family: var(--mono, monospace); font-size: 11px; }
.tbl { width: 100%; border-collapse: collapse; }
.tbl th, .tbl td { text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--line, #222); font-size: 13px; }
.tbl th { color: var(--muted, #888); font-weight: 500; }
.bars > i.bar[data-col] { display: inline-block; height: 100%; flex: 1; margin: 0 1px; background: var(--accent, #7d6bff); border-radius: 2px 2px 0 0; min-width: 2px; }
</style>
