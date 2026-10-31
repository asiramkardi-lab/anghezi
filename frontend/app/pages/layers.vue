<script setup lang="ts">
const { get } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])
const methods = ref<string[]>([])
onMounted(async () => {
  try { models.value = (await get('/api/models')).models } catch {}
  try { methods.value = (await get('/api/kv/methods')).methods } catch {}
})

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  dataset: 'allenai/openbookqa',
  row_idx: 275 as number | null,
  custom_prompt: '',
  max_tokens: 256,
  method: 'h2o',      // eviction method for the Global Importance Map
  frac: 0.2,          // cache budget for that method
})
const busy = ref(false); const error = ref(''); const res = ref<any>(null)
const layerSel = ref(0); const headMode = ref<'all' | number>('all')
const canvasW = 420

async function runMaps() {
  busy.value = true; error.value = ''
  try {
    const { result } = await run<any>('/api/attn/maps', { ...form })
    res.value = result
    layerSel.value = 0
  } catch (e: any) { error.value = e.message || String(e) } finally { busy.value = false }
}

// Global Importance Map: layers ranked by aggregate head importance (imp_score).
function gim() { return res.value?.global_importance || null }
function rankedLayers() {
  const g = gim(); if (!g?.ranked?.length) return []
  return g.ranked.map((li: number, r: number) => ({ li, rank: r + 1, ...g.layers[li] }))
}
function gimErr() { return gim()?.error || '' }
function depthBand(l: number, n: number) {
  const t = n > 1 ? l / (n - 1) : 0
  return t < 1 / 3 ? 'early' : t < 2 / 3 ? 'mid' : 'late'
}

function curLayer() { return res.value?.layers?.[layerSel.value] }
function heatCanvas() {
  const l = curLayer(); if (!l) return
  const cv: HTMLCanvasElement | null = document.getElementById('heat') as HTMLCanvasElement
  if (!cv) return
  const ctx = cv.getContext('2d'); if (!ctx) return
  const M = l.matrix_res.rows
  const px = canvasW / M
  cv.width = canvasW; cv.height = canvasW
  ctx.fillStyle = '#0b0d12'; ctx.fillRect(0, 0, cv.width, cv.height)
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      const v = l.matrix[i][j]
      // queries on rows, keys on cols; upper-triangular (causal) shown
      const alpha = Math.min(1, v * 6)
      ctx.fillStyle = `rgba(125,107,255,${alpha.toFixed(3)})`
      ctx.fillRect(j * px, i * px, px + 0.5, px + 0.5)
    }
  }
}
watch(() => [layerSel.value, headMode.value, res.value], () => { nextTick(heatCanvas) })

function headVals() {
  const h = curLayer()?.per_head || []
  if (headMode.value === 'all') return h
  return h.filter((x: any) => x.head === headMode.value)
}
</script>

<template>
  <h1>تب ۴ — تأثیر لایه‌ها و هدهای مختلف (توجه واقعی)</h1>
  <p class="muted">ماتریس‌های توجه واقعی (eager) هر لایه و هد روی پرامپت؛ «دریافت» هر سر و لایه، بالایِ توجه، و گرم‌مپ ماتریس برای مقایسه.**</p>

  <div class="card">
    <div class="grid4">
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>دیتاست <input v-model="form.dataset" /></label>
      <label>ردیف <input type="number" v-model.number="form.row_idx" /></label>
      <label>سقف توکن <input type="number" v-model.number="form.max_tokens" /></label>
    </div>
    <div class="grid4" style="margin-top:8px">
      <label class="tip" title="روشِ KV-Eviction برای نقشهٔ اهمیتِ سراسری: لایه‌ها بر اساسِ اهمیتِ تجمیعیِ هدهای توجهشان + سهمِ نگه‌داریِ این روش مرتبه‌بندی می‌شوند.">روش (برای نقشهٔ اهمیت) <select v-model="form.method"><option v-for="m in methods" :key="m" :value="m">{{ m }}</option></select></label>
      <label class="tip" title="بودجهٔ KV (frac) که روش در آن با بودجهٔ لایه‌ای کار می‌کند.">frac <input type="range" min="0.05" max="0.6" step="0.025" v-model.number="form.frac" /><span class="mono">{{ Math.round(form.frac * 100) }}%</span></label>
      <label>ورود دستی <input v-model="form.custom_prompt" placeholder="اختیاری" /></label>
    </div>
    <button class="btn" :disabled="busy" @click="runMaps">{{ busy ? 'در حال forward…' : '▶ خواندن توجه + نقشهٔ اهمیت' }}</button>
    <span v-if="res" class="muted small"> N={{ res.N }} · لایه‌ها={{ res.n_layers }} · block={{ res.block }} · {{ res.device }}</span>
  </div>
  <div v-if="error" class="card warn">{{ error }}</div>

  <div v-if="gim()" class="card">
    <h3 class="tip" title="Global Importance Map: هر لایهٔ مدل بر اساسِ اهمیتِ تجمیعیِ هدهای توجهش مرتبه‌بندی می‌شود — ترکیبی از (الف) تمرکز/برونتیپ‌بودنِ توجهِ هر هد (focus) و (ب) سهمِ نگه‌داریِ روشِ انتخابی از کشِ همان هد (method_keep). تغییرِ روشِ انتخابی، رتبه‌بندیِ عمق‌ها را عوض می‌کند و نشان می‌دهد کدام عمقِ مدل بیشتر به نگه‌داریِ کشِ آن روش کمک می‌کند.">
      نقشهٔ اهمیتِ سراسری (Global Importance Map) — رتبه‌بندیِ لایه‌ها بر اساسِ اهمیتِ تجمیعیِ هدها
      <span class="mono muted">· روش: {{ gim().method }} · Q/K: {{ gim().kq_source }} · بودجهٔ لایه‌ای: {{ gim().budget }}</span>
    </h3>
    <div v-if="gimErr()" class="warn small">خطا در محاسبهٔ نقشه: {{ gimErr() }}</div>
    <div v-else class="grid2">
      <!-- ranked bar chart -->
      <div>
        <h4 class="small muted" style="margin-bottom:6px">اهمیتِ تجمیعیِ هر لایه (رتبهٔ بالاتر = مهم‌تر برای این روش)</h4>
        <div v-for="l in rankedLayers().slice(0, 30)" :key="'r'+l.layer" class="polrow">
          <span class="mono small" style="width:70px">L{{ l.layer }}
            <span class="muted" :class="'band-'+depthBand(l.layer, res.n_layers)">·{{ depthBand(l.layer, res.n_layers) }}</span></span>
          <span class="mono small" style="width:26px">#{{ l.rank }}</span>
          <div class="track">
            <div class="fill" :style="{width: (l.imp_score*100).toFixed(1)+'%',
              background: l.rank<=3 ? 'var(--good)' : l.rank<=8 ? 'var(--accent)' : 'var(--accent2)',
              opacity: .95}"></div>
          </div>
          <span class="mono small" style="width:54px">{{ l.imp_score.toFixed(3) }}</span>
          <span class="mono small muted" style="width:92px">focus {{ l.focus_mean.toFixed(2) }} · keep {{ l.method_keep.toFixed(1) }}</span>
        </div>
        <p class="small muted">نوار = اهمیتِ تجمیعیِ لایه (۰–۱، ترکیبِ ۰٫۶·focus + ۰٫۴·نگه‌داریِ روش). <span style="color:var(--good)">سبز</span> = ۳ رتبهٔ اول · <span style="color:var(--accent)">بنفش</span> = ۴–۸ · بقیه آبی. برچسب early/mid/late = عمقِ نسبیِ لایه.</p>
      </div>
      <!-- depth profile + top-5 callout -->
      <div>
        <h4 class="small muted" style="margin-bottom:6px">پروفایلِ عمق (لایهٔ ۰ ← آخرین) بر اساسِ focus</h4>
        <div class="bars" style="height:120px; align-items:flex-end">
          <div v-for="(l, i) in (gim().layers||[])" :key="'d'+i" class="bar"
               :style="{height: Math.min(110, l.focus_norm*110) + 'px',
                        background: i===layerSel ? 'var(--accent2)' : 'var(--accent)',
                        opacity: .55 + .45*l.focus_norm}"
               :title="`L${l.layer}: focus ${l.focus_mean} keep ${l.method_keep}`" />
        </div>
        <div class="small muted" style="margin-top:4px; display:flex; justify-content:space-between">
          <span>لایهٔ ۰ (زیرین)</span><span>لایهٔ {{ res.n_layers-1 }} (بالا)</span>
        </div>

        <h4 class="small muted" style="margin:10px 0 4px">مهم‌ترین ۵ لایه برای «{{ gim().method }}»</h4>
        <ol class="toklist">
          <li v-for="l in rankedLayers().slice(0,5)" :key="'t'+l.layer" class="mono small">
            <b>L{{ l.layer }}</b> ({{ depthBand(l.layer, res.n_layers) }}) — imp {{ l.imp_score.toFixed(3) }} ·
            focus {{ l.focus_mean.toFixed(3) }} · نگه‌داری {{ l.method_keep.toFixed(1) }} توکن
          </li>
        </ol>
        <p class="small muted">focus = ۰٫۵·(۱−برونتیپ‌بودن نرمال‌شده) + ۰٫۵·حجمِ توجهِ تک‌توکنیِ هر هد (میانگین روی هدها). نگه‌داری = میانگینِ توکن‌هایِ top‑budgetِ هر هد که در مجموعهٔ نگه‌داشته‌شدهٔ روش قرار دارند. تغییرِ روش، این رتبه‌ها را عوض می‌کند.</p>
      </div>
    </div>
  </div>

  <div v-if="res" class="grid2">
    <div class="card">
      <h3>پیمایش لایه‌ها</h3>
      <input type="range" min="0" :max="res.n_layers - 1" v-model.number="layerSel" style="width:100%" />
      <div class="layermeta">
        <span class="mono">لایه {{ layerSel }} / {{ res.n_layers - 1 }}</span>
        <span class="muted">recv_mean {{ curLayer()?.recv_mean }} · max {{ curLayer()?.recv_max }} · ent {{ curLayer()?.entropy }} · sink {{ curLayer()?.sink_frac }}</span>
      </div>
      <canvas id="heat" style="width:100%; max-width:420px; border-radius:8px; border:1px solid var(--border)"></canvas>
      <p class="small muted">ردیف = پرسش (query)، ستون = کلید (key). فقط مثلث بالایی معتبر است (علی).</p>

      <h3 style="margin-top:14px">هدهای این لایه</h3>
      <label class="chk"><input type="radio" value="all" v-model="headMode" /> همهٔ هدها</label>
      <label v-for="h in (curLayer()?.per_head||[]).slice(0,16)" :key="h.head" class="chk">
        <input type="radio" :value="h.head" v-model="headMode" /> head {{ h.head }} (recv {{ h.recv_mean }})</label>

      <ul class="toklist">
        <li v-for="t in (curLayer()?.per_head?.[0]?.top_keys || []).slice(0, 10)" :key="t.idx" class="mono small">
          <b>{{ t.idx }}</b> «{{ t.tok }}» gain {{ t.val }}</li>
      </ul>
    </div>

    <div>
      <div class="card">
        <h3>منحنی توجه دریافتی در هر لایه (نرمال‌شده)</h3>
        <div class="bars" style="height:120px; align-items:flex-end">
          <div v-for="(l, i) in res.layers" :key="i" class="bar"
               :style="{height: Math.min(110, l.recv_mean * 2200) + 'px', background: i === layerSel ? 'var(--accent2)' : 'var(--accent)'}"
               :title="`layer ${i}: ${l.recv_mean}`" />
        </div>
      </div>
      <div class="card">
        <h3>توکن‌های پرتوجو (بالای توجه، لایهٔ {{ layerSel }})</h3>
        <ol class="toklist">
          <li v-for="(hk, i) in (curLayer()?.per_head?.[0]?.top_keys || []).slice(0, 8)" :key="hk.idx" class="mono small">
            {{ i + 1 }}. «{{ hk.tok }}» = {{ hk.val }}</li>
        </ol>
      </div>
      <div class="card">
        <h3>توکن‌های پرامپت</h3>
        <div class="toktable">
          <template v-for="(t, i) in (res.tokens || []).slice(0, 160)" :key="i">
            <span class="tp"><i>{{ i }}</i>{{ t }}</span>
          </template>
        </div>
        <p class="small muted">جابه‌جایی با نوار لایه — توکن‌های مربوط به کلیدهای پر توجهِ هد اول برجسته می‌شوند.</p>
      </div>
    </div>
  </div>
</template>

<style scoped>
h4 { margin: 8px 0 4px; }
.band-early { color: var(--accent2); }
.band-mid { color: var(--accent); }
.band-late { color: var(--good); }
</style>
