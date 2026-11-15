<script setup lang="ts">
// ============================================================================
// جریان ۳ قدمه — نسخهٔ ساده و روایی (UI/UX rewrite)
// ① پرامپت بده، جواب را ببین
// ② هر توکنِ پرامپت را حذف کن، ببین چه اتفاقی برای جواب می‌افتد
// ③ توکن‌های مهم را ببین
// ============================================================================
import { ref, computed, nextTick, onMounted, watch } from 'vue'
const { get } = useApi()
const { run } = useJob()

const models = ref<{ id: string }[]>([])
const allMethods = ref<string[]>([])
const mMeta = ref<Record<string, { frac: boolean; sink: boolean; window: boolean }>>({})
onMounted(async () => {
  try { models.value = (await get('/api/models')).models } catch {}
  try { allMethods.value = (await get('/api/kv/methods')).methods.filter((m: string) => m !== 'full_kv') } catch {}
  try {
    const r = await get('/api/kv/method-meta')
    for (const x of r.meta) mMeta.value[x.method] = x
  } catch {}
  // default per-method config (future_kl = our method, included for UI completeness)
    const c: Record<string, any> = { future_kl: { active: true, frac: null, sink: 4, window: 32 } }
    for (const nm of allMethods.value) c[nm] = { active: true, frac: null, sink: 4, window: 32 }
    cfg.value = c
})

// ---------------- form ----------------
const form = ref({
  model_id: 'google/gemma-3-1b-pt',
  custom_prompt: 'A system stores energy in three variables. First x equals 45. Second y equals x times 2 minus 10. Third z equals y plus 20 divided by 4. Finally w equals z squared minus 15. What is the final value of w?',
  m: 100,
  do_sample: false,
  temperature: 1.0,
  top_p: 1.0,
  frac: 0.2,
})
const busy = ref(false)
const error = ref('')
const res = ref<any>(null)

async function runFlow() {
  busy.value = true; error.value = ''; res.value = null
  try {
    const { result } = await run<any>('/api/flow/run', {
      model_id: form.value.model_id, custom_prompt: form.value.custom_prompt,
      m: form.value.m, do_sample: form.value.do_sample,
      temperature: form.value.temperature, top_p: form.value.top_p,
      frac: form.value.frac, metric: 'kl',
    })
    res.value = result
    await nextTick()
    // auto-select the most important user token so step 2 shows the star result immediately
    const us = (result.prompt_tokens || []).filter((t: any) => t.user)
    const pool = us.length ? us : (result.prompt_tokens || [])
    const top = pool.reduce((a: any, b: any) => (b.imp > (a?.imp || -1) ? b : a), null)
    if (top) selTok.value = top.i
    setTimeout(() => step2El.value?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 200)
  } catch (e: any) { error.value = e.message || String(e) } finally { busy.value = false }
}

// ---------------- data ----------------
function tokens() { return res.value?.prompt_tokens || [] }
function fmt(v: any, d = 3) { return v == null ? '—' : Number(v).toFixed(d) }
function chip(s: any): string {
  if (s == null || s === '') return '·'
  let t = String(s)
  if (t === ' ') return '·'
  t = t.replace(/\n/g, '⏎')
  return t
}

// ---------------- STEP 2: selected token + real regeneration diff ----------------
const selTok = ref<number | null>(null)
const step2El = ref<HTMLElement | null>(null)
function selTokData() {
  if (selTok.value == null) return null
  return tokens().find((t: any) => t.i === selTok.value) || null
}
const abl = ref<any>(null)
const ablBusy = ref(false)
let ablTimer: any = null
watch(selTok, () => {
  abl.value = null
  if (ablTimer) clearTimeout(ablTimer)
  if (selTok.value == null || !res.value) return
  ablTimer = setTimeout(async () => {
    ablBusy.value = true
    try {
      const { result } = await run<any>('/api/flow/ablate', {
        model_id: form.value.model_id, custom_prompt: form.value.custom_prompt,
        m: form.value.m, idx: selTok.value,
      })
      abl.value = result
    } catch (e: any) { abl.value = { error: e.message || String(e) } } finally { ablBusy.value = false }
  }, 300)
})

const refText = computed(() => abl.value && !abl.value.error ? abl.value.ref_tokens.join('') : '')
const ablText = computed(() => abl.value && !abl.value.error ? abl.value.abl_tokens.join('') : '')
// per-token segments (raw chars, no chip transform) so we can highlight the
// changed parts INSIDE the readable text — this is what makes the diff understandable
const refSegs = computed(() => {
  const a = abl.value; if (!a || a.error) return []
  return a.ref_tokens.map((t: string, k: number) => ({ t, k, diff: a.changed[k] }))
})
const ablSegs = computed(() => {
  const a = abl.value; if (!a || a.error) return []
  return a.abl_tokens.map((t: string, k: number) => ({ t, k, diff: a.changed[k] }))
})
const diffVerdict = computed(() => {
  const a = abl.value
  if (!a || a.error) return null
  if (a.n_changed === 0) return { cls: 'v-ok', txt: 'جواب یکسان ماند — این توکن مهم نبود.' }
  const pct = Math.round((a.n_changed / Math.max(1, a.n_total)) * 100)
  if (pct >= 50) return { cls: 'v-bad', txt: `اثر بسیار شدید: ${a.n_changed} از ${a.n_total} توکنِ جواب (${pct}٪) عوض شد.` }
  if (pct >= 15) return { cls: 'v-warn', txt: `اثر واضح: ${a.n_changed} از ${a.n_total} توکنِ جواب (${pct}٪) عوض شد.` }
  return { cls: 'v-mild', txt: `اثر جزئی: فقط ${a.n_changed} از ${a.n_total} توکنِ جواب (${pct}٪) عوض شد.` }
})

// ---------------- STEP 4: compare with the 21 other methods ----------------
const cmp = ref<any>(null)
const cmpBusy = ref(false)
const selMethod = ref<string>('future_kl')
const selCmpTok = ref<number | null>(null)
const showCfg = ref(false)
const showMatrix = ref(false)
const cfg = ref<Record<string, { active: boolean; frac: number | null; sink: number; window: number }>>({})

// method categories (fixed, human-readable)
const CATEGORIES: { key: string; label: string; members: string[] }[] = [
  { key: 'ours', label: 'روش ما', members: ['future_kl'] },
  { key: 'attn', label: 'بر پایهٔ Attention (حافظهٔ توجه)', members: ['h2o', 'snapkv', 'streaming_llm', 'fastgen', 'first_k', 'last_k', 'pyramidkv'] },
  { key: 'query', label: 'بر پایهٔ Query / کلیدیابی', members: ['quest', 'sparq', 'kvzip', 'duo_attention', 'kivi', 'kvquant', 'palu'] },
  { key: 'adaptive', label: 'انطباقی / ترکیبی', members: ['rocketkv', 'rdkv', 'lukv', 'adakv', 'foresightkv', 'kvpop', 'mmr_greedy'] },
  { key: 'rand', label: 'خط مبنا (بازدار)', members: ['random'] },
]
function metaOf(nm: string) {
  return mMeta.value[nm] || { frac: true, sink: false, window: false }
}
function methodsIn(catKey: string): string[] {
  const cat = CATEGORIES.find((c) => c.key === catKey)
  return cat ? cat.members : []
}
// apply a value to every method of a category (only if the method uses that knob)
function setCat(catKey: string, knob: 'frac' | 'sink' | 'window', val: number | null) {
  for (const nm of methodsIn(catKey)) {
    const c = cfg.value[nm]; if (!c) continue
    const m = metaOf(nm)
    if (knob === 'frac' && m.frac) c.frac = (val == null ? null : val)
    if (knob === 'sink' && m.sink) c.sink = val
    if (knob === 'window' && m.window) c.window = val
  }
}
// build the overrides payload for the backend (only non-default knobs, only active methods)
function buildOverrides() {
  const ov: Record<string, any> = {}
  for (const [nm, c] of Object.entries(cfg.value)) {
    if (!c.active) continue
    const m = metaOf(nm)
    const o: any = {}
    if (m.frac && c.frac != null) o.frac = c.frac
    if (m.sink) o.sink = c.sink
    if (m.window) o.window = c.window
    if (Object.keys(o).length) ov[nm] = o
  }
  return ov
}
function activeMethods(): string[] {
  // future_kl is OUR method (computed separately by the backend) — never a kv_bench name
  return Object.entries(cfg.value).filter(([, c]) => c.active).map(([nm]) => nm).filter(nm => nm !== 'future_kl')
}

async function runCompare() {
  cmpBusy.value = true; cmp.value = null; selCmpTok.value = null
  try {
    const { result } = await run<any>('/api/flow/compare', {
      model_id: form.value.model_id, custom_prompt: form.value.custom_prompt,
      m: form.value.m, frac: form.value.frac,
      methods: activeMethods(),
      overrides: buildOverrides(),
    })
    cmp.value = result
    setTimeout(() => cmpEl.value?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100)
  } catch (e: any) { cmp.value = { error: e.message || String(e) } } finally { cmpBusy.value = false }
}

function cmpMethods() { return cmp.value?.methods || [] }
// methods to actually display (respect the "فعال" toggle of our method)
function shownMethods(): any[] {
  return cmpMethods().filter((p: any) => p.method !== 'future_kl' || cfg.value['future_kl']?.active !== false)
}
function cmpTokens() { return (cmp.value?.tokens || []).filter((t: any) => t.user) }
function ourKeepSet(): Set<number> {
  const ours = cmpMethods().find((p: any) => p.method === 'future_kl')
  if (!ours) return new Set()
  return new Set<number>(ours.kept.map((k: boolean, i: number) => k ? i : -1).filter((i: number) => i >= 0))
}
// agreement with OUR method over user tokens: Jaccard = |both keep| / |either keeps|
function agreementWithOurs(p: any) {
  const ours = ourKeepSet()
  const userTokens = cmpTokens()
  let inter = 0, uni = 0
  for (const t of userTokens) {
    const a = ours.has(t.i), b = p.kept[t.i]
    if (a || b) uni++
    if (a && b) inter++
  }
  return { inter, uni, pct: uni ? Math.round(100 * inter / uni) : 0 }
}
const rankedAgreement = computed(() => {
  if (!cmp.value || cmp.value.error) return []
  return shownMethods().map((p: any) => {
    const a = agreementWithOurs(p)
    return { ...p, agree_pct: a.pct, agree_inter: a.inter, agree_uni: a.uni }
  }).sort((x: any, y: any) => y.agree_pct - x.agree_pct)
})
function selCmpTokData() {
  if (!cmp.value || selCmpTok.value == null) return null
  return cmp.value.tokens.find((t: any) => t.i === selCmpTok.value) || null
}
const cmpEl = ref<HTMLElement | null>(null)

// 5-dim per-token feature vector (all measured from the real model)
const VEC_DIMS: { key: string; label: string; fa: string; color: string; hint: string }[] = [
  { key: 'fk', label: 'FK', fa: 'روشِ ما', color: '#34d399', hint: 'اهمیت در روش Future-KL ما' },
  { key: 'agree', label: 'AGR', fa: 'هم‌راستایی', color: '#7c5cff', hint: 'سهمِ روش‌هایی که آن را نگه می‌دارند' },
  { key: 'attn', label: 'ATT', fa: 'توجه', color: '#22d7ee', hint: 'توجهی که مدل به این توکن می‌دهد' },
  { key: 'pos', label: 'POS', fa: 'موقعیت', color: '#fbbf24', hint: 'موقعیت در پرامپت (۰=آغاز، ۱=پایان)' },
  { key: 'other', label: 'OTH', fa: 'دیگران', color: '#f87171', hint: 'قوی‌ترین اهمیت در روش‌های دیگر' },
]
function vecOf(t: any) { return t?.vec || { fk: 0, agree: 0, attn: 0, pos: 0, other: 0 } }
function vecTitle(t: any): string {
  const v = vecOf(t)
  return VEC_DIMS.map(d => `${d.fa}=${v[d.key].toFixed(3)}`).join(' · ')
}
// ---- big token × method matrix ----
// rows = user tokens (the input), columns = each method. Cell = keep(✓)/evict(✗) + importance.
function matrixMethods(): any[] {
  return shownMethods()   // respects the "فعال" toggle
}
function matrixTokens(): any[] {
  return cmpTokens()    // user tokens only
}
function cellInfo(tok: any, mi: number) {
  const p = matrixMethods()[mi]
  if (!p) return { kept: false, imp: 0 }
  return { kept: !!p.kept[tok.i], imp: p.imp[tok.i] }
}
// a method column is "interesting" (not a keep-all / not all-evict)
function colIsUniform(mi: number): boolean {
  const toks = matrixTokens(); if (!toks.length) return true
  let all = cellInfo(toks[0], mi).kept
  for (const t of toks) { if (cellInfo(t, mi).kept !== all) return false }
  return true
}
function rankedUser() {
  return tokens().filter((t: any) => t.user).sort((a: any, b: any) => b.imp - a.imp)
}
const maxImp = computed(() => Math.max(1e-9, ...rankedUser().map((t: any) => t.imp)))
const keepSet = computed(() => new Set<number>(res.value?.important?.keep || []))
</script>

<template>
<div class="flowx">
  <!-- ============ hero ============ -->
  <div class="hero">
    <h1>روش Future-KL در ۴ قدم ساده</h1>
    <p class="hero-sub">
      <b>۱</b> یک پرامپت به مدل بده و <b>جوابش</b> را توکن‌به‌توکن ببین.
      <b>۲</b> حالا هر توکنِ پرامپت را <b>یکی‌یکی حذف</b> کن و ببین چه اتفاقی برای جواب می‌افتد.
      <b>۳</b> توکنی که حذفش جواب را خراب می‌کند = <b>مهم</b> است.
      <b>۴</b> حالا ببین <b>۲۱ روشِ دیگر</b> هم کدام توکن‌ها را مهم می‌دانند و با ما تا چه حد هم‌راستا هستند.
    </p>
    <p class="hero-note">همهٔ آنچه می‌بینی از اجرای واقعیِ مدل است — هیچ عددی ساختگی نیست.</p>
  </div>

  <!-- ============ STEP 1 ============ -->
  <div class="card s1">
    <div class="shead">
      <div class="snum">۱</div>
      <div>
        <h2>پرامپت بده و جواب را ببین</h2>
        <p class="sdesc">یک سوال یا متن بنویس. مدل جوابش را توکن‌به‌توکن تولید می‌کند.</p>
      </div>
    </div>

    <label class="lbl">پرامپت</label>
    <textarea v-model="form.custom_prompt" rows="3" dir="auto" class="ta" :disabled="busy"
      placeholder="سوال یا متنت را اینجا بنویس…"></textarea>

    <div class="params">
      <label class="pbox">
        <span>مدل</span>
        <select v-model="form.model_id" :disabled="busy">
          <option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option>
        </select>
      </label>
      <label class="pbox">
        <span>افقِ ارزیابی: <b class="mono">{{ form.m }}</b> توکنِ آینده <small class="muted">(حداقل ۱۰۰)</small></span>
        <input type="range" v-model.number="form.m" min="100" max="200" step="10" :disabled="busy">
      </label>
      <label class="pbox chk">
        <input type="checkbox" v-model="form.do_sample" :disabled="busy">
        <span>تولید با تصادف<br><small class="muted">خاموش = حتمی و تکرارپذیر</small></span>
      </label>
    </div>
    <div v-if="form.do_sample" class="params sub">
      <label class="pbox">
        <span>دما: <b class="mono">{{ form.temperature }}</b></span>
        <input type="range" v-model.number="form.temperature" min="0.1" max="2" step="0.1">
      </label>
      <label class="pbox">
        <span>top-p: <b class="mono">{{ form.top_p }}</b></span>
        <input type="range" v-model.number="form.top_p" min="0.1" max="1" step="0.05">
      </label>
    </div>

    <button class="go" :disabled="busy || !form.custom_prompt.trim()" @click="runFlow">
      {{ busy ? '⏳ در حال اجرا روی GPU…' : '▶ تولید جواب + سنجش اهمیت توکن‌ها' }}
    </button>
    <div v-if="error" class="err">خطا: {{ error }}</div>

    <div v-if="res" class="genbox">
      <div class="genhead">
        <b>جوابِ مدل:</b>
        <span class="muted small">{{ res.generation.m_eff }} توکن ({{ res.generation.do_sample ? 'تصادفی' : 'حتمی' }}) · اثرِ حذف در قدم ۲ روی {{ res.generation.m }} توکنِ آینده سنجیده می‌شود</span>
      </div>
      <div class="gtoks">
        <span v-for="(t, k) in res.generation.tokens" :key="k" class="gtok">{{ chip(t) }}</span>
      </div>
      <p class="small muted">هر کاشی یک توکن واقعی است. حالا برو قدم ۲ و ببین کدام توکن‌های پرامپت این جواب را می‌سازند.</p>
    </div>
  </div>

  <!-- ============ STEP 2 ============ -->
  <div v-if="res?.prompt_tokens" ref="step2El" class="card s2">
    <div class="shead">
      <div class="snum">۲</div>
      <div>
        <h2>هر توکنِ پرامپت را حذف کن — چه اتفاقی می‌افتد؟</h2>
        <p class="sdesc">
          برای <b>هر</b> توکن، یک‌بار آن را حذف کردیم و جواب را از نو تولید کردیم.
          اثرِ هر حذف، مجموعِ دگرگونیِ توزیع روی <b>{{ res?.generation?.m ?? 100 }} توکنِ آینده</b> است (حداقل ۱۰۰ گام؛ اگر مدل زودتر تمام کند، ادامه با EOS پُر می‌شود و اثر همان‌جا هم سنجیده می‌شود).
          <b>رنگِ هر کاشی = شدت تأثیرش</b> (بنفش پررنگ = حذفش جواب را خیلی عوض می‌کند).
          روی هر کاشی بزن تا جوابِ <b>قبل و بعدِ حذف</b> را توکن‌به‌توکن ببینی.
        </p>
      </div>
    </div>

    <div class="tokrow-label">پرامپت تو، توکن‌به‌توکن <span class="hint">— روی هرکدام بزن</span>:</div>
    <div class="ptoks">
      <span v-for="t in tokens()" :key="t.i"
            class="ptok"
            :class="{ sel: selTok === t.i, kept: keepSet.has(t.i), ghost: !t.user }"
            :style="{ background: `rgba(125,107,255,${(0.06 + t.imp_n * 0.85).toFixed(3)})` }"
            :title="`اثر حذف: ${fmt(t.imp)}`"
            @click="selTok = (selTok === t.i ? null : t.i)">{{ chip(t.text) }}<i v-if="keepSet.has(t.i)" class="kstar">★</i></span>
    </div>
    <div class="legend">
      <span><i style="background:rgba(125,107,255,.08)"></i> کم‌اثر</span>
      <span><i style="background:rgba(125,107,255,.9)"></i> بسیار مؤثر</span>
      <span class="ks">★ = در فهرست مهم (قدم ۳)</span>
      <span class="muted">کاشی‌های کم‌رنگ = قالب گفتگو، نه متن تو</span>
    </div>

    <div v-if="selTokData()" class="beforeafter">
      <div class="ba-head">
        <div class="ba-title">
          <b>اگر توکن «{{ chip(selTokData().text) }}» را از پرامپت حذف کنیم:</b>
          <span v-if="diffVerdict" class="verdict" :class="diffVerdict.cls">{{ diffVerdict.txt }}</span>
        </div>
        <span v-if="ablBusy" class="muted small">⏳ مدل همین حالا، بدون این توکن، دوباره جواب می‌دهد…</span>
      </div>

      <div v-if="abl && !abl.error" class="ba-rows">
        <!-- measured effect of the removal on the real model -->
        <div class="ba-nums small">
          <span class="muted">اثرِ اندازه‌گیری‌شدهٔ حذفِ این توکن روی مدلِ واقعی:</span>
          <b>اثرِ Future-KL (مجموعِ KL گام‌ها) = {{ fmt(abl.imp_kl) }}</b>
          <span class="muted">·</span>
          <b>افزایشِ زیانِ جوابِ مرجع (ΔNLL) = {{ fmt(abl.dnll) }}</b>
          <span class="muted">(حذفِ فیزیکیِ توکن از پرامپت، نه ماسکِ توجه · اثر روی {{ abl.m }} گامِ آینده سنجیده شد)</span>
        </div>
        <!-- readable text with the changed parts highlighted inline -->
        <div class="ba-txt">
          <div class="ba-txt-row refrow">
                      <span class="ba-lab">جوابِ عادی:</span>
                      <span class="txt" dir="ltr"><span v-for="s in refSegs" :key="'r'+s.k" class="seg" :class="{ hit: s.diff }">{{ s.t }}</span></span>
                    </div>
                    <div class="ba-txt-row altrow">
                      <span class="ba-lab after">جوابِ بدون آن توکن:</span>
                      <span class="txt" dir="ltr"><span v-for="s in ablSegs" :key="'a'+s.k" class="seg" :class="{ hit: s.diff }">{{ s.t }}</span></span>
                    </div>
                    <p class="small muted" style="margin:8px 0 0">هایلایت <span class="d-old">زرد</span> = توکنی که در جوابِ عادی بود و حالا نیست · هایلایت <span class="d-new">قرمز</span> = توکنِ تازه‌ای که جایش قرار گرفت.</p>
        </div>

        <!-- token-level detail, collapsed by default -->
        <details class="tokdetail">
          <summary>نمایشِ توکن‌به‌توکن (هر کاشی = یک توکن واقعی)</summary>
          <div class="ba-row">
            <span class="ba-lab">مرجع</span>
            <span v-for="(t, k) in abl.ref_tokens" :key="'r'+k" class="rtok" :class="{ diff: abl.changed[k] }" :title="`توکنِ ${k+1}‌امِ جواب`">{{ chip(t) }}</span>
          </div>
          <div class="ba-row">
            <span class="ba-lab after">بدون آن توکن</span>
            <span v-for="(t, k) in abl.abl_tokens" :key="'a'+k" class="rtok" :class="{ diff: abl.changed[k] }" :title="`توکنِ ${k+1}‌امِ جواب`">{{ chip(t) }}</span>
          </div>
        </details>
      </div>
      <div v-else-if="abl && abl.error" class="err small">خطا: {{ abl.error }}</div>
    </div>
    <p v-else class="pick-hint">⬆️ روی هر توکن بزن تا ببینی حذفش چه می‌کند.</p>
  </div>

  <!-- ============ STEP 3 ============ -->
  <div v-if="res?.prompt_tokens" class="card s3">
    <div class="shead">
      <div class="snum">۳</div>
      <div>
        <h2>نتیجه: توکن‌های مهم پرامپت</h2>
        <p class="sdesc">
          تو می‌گویی <b>چند درصدِ توکن‌ها را نگه داری</b> — بقیه حذف می‌شوند و حافظهٔ KV آزاد می‌شود.
          نگه‌داشته‌شده‌ها (★) همان‌هایی هستند که حذفشان جواب را به‌شدت خراب می‌کند.
        </p>
      </div>
    </div>

    <div class="params">
      <label class="pbox wide">
        <span>سهم نگه‌داشتنی: <b class="mono">{{ Math.round(form.frac * 100) }}٪</b> از توکن‌های پرامپت</span>
        <input type="range" v-model.number="form.frac" min="0.05" max="0.9" step="0.05"
               @input="res && (res.important.K = Math.max(1, Math.round(form.frac * rankedUser().length)))">
      </label>
    </div>

    <div class="rankbig">
      <div v-for="(t, i) in rankedUser().slice(0, 15)" :key="t.i" class="rbrow"
           :class="{ top: keepSet.has(t.i) }" @click="selTok = t.i; step2El?.scrollIntoView({ behavior: 'smooth' })"
           :title="`اثر حذف: ${fmt(t.imp)}`">
        <span class="rno">№{{ i + 1 }}</span>
        <span class="rtok-lab">{{ chip(t.text) }}</span>
        <div class="bar"><div class="barfill" :style="{ width: (100 * t.imp / maxImp).toFixed(1) + '%' }"></div></div>
        <span class="rval mono">{{ fmt(t.imp) }}</span>
        <span v-if="keepSet.has(t.i)" class="rstar">★ نگه</span>
      </div>
    </div>
    <p class="small muted">عدد کنار هر توکن = <b>اثر حذف</b>: مجموعِ دگرگونیِ جواب هنگام حذفِ آن توکن. ستاره‌دارها نگه می‌مانند؛ بقیه برای آزادسازی حافظه حذف می‌شوند.</p>
  </div>

  <!-- ============ STEP 4: compare with the other 21 methods ============ -->
  <div v-if="res?.prompt_tokens" ref="cmpEl" class="card s4">
    <div class="shead">
      <div class="snum">۴</div>
      <div>
        <h2>مقایسه با ۲۱ روشِ دیگر — جدولِ «کدام توکن، در کدام روش، حذف/نگه»</h2>
        <p class="sdesc">
          همین پرامپت را با <b>روش‌های معروفِ فشرده‌سازی KV</b> روی همین مدل واقعی می‌سنجیم.
          هر <b>ستون</b> = یک روش، هر <b>سطر</b> = یک توکنِ ورودیِ تو. هر خانه می‌گوید آن روش آن توکن را
          <b>نگه می‌دارد ✓</b> (با چه اهمیت) یا <b>حذف می‌کند ✗</b>.
        </p>
      </div>
    </div>

    <!-- per-category config -->
    <div class="cfg">
      <button class="cfg-toggle" @click="showCfg = !showCfg">
        ⚙️ پیکربندیِ بودجه و پارامترها (به تفکیک دستهٔ روش) <span class="muted small">— فقط پارامترهایی که هر روش واقعاً مصرف می‌کند</span>
        <span class="cfg-arrow">{{ showCfg ? '▲' : '▼' }}</span>
      </button>
      <div v-if="showCfg" class="cfg-body">
        <p class="small muted cfg-note">
          «سهم بودجه» = چند درصد از توکن‌ها نگه داشته شود (بودجهٔ حافظهٔ KV). «sink» = چند توکنِ اولِ
          ثابت که هرگز حذف نمی‌شود. «پنجره» = چند توکنِ اخیر که همیشه نگه داشته می‌شود.
          اگر روی یک <b>دسته</b> تغییر بدهی، همهٔ روش‌های همان دسته همان مقدار را می‌گیرند؛ روی هر روش می‌توانی جداگانه هم بگذاری.
        </p>
        <div v-for="cat in CATEGORIES" :key="cat.key" class="cfg-cat">
          <div class="cfg-cat-head">
            <b>{{ cat.label }}</b>
            <span class="muted small">({{ methodsIn(cat.key).length }} روش)</span>
            <span class="cfg-cat-knobs">
              <label class="ck"><input type="checkbox" :checked="methodsIn(cat.key).some(nm => cfg[nm]?.active)" @change="$event.target.checked ? methodsIn(cat.key).forEach(nm => cfg[nm] && (cfg[nm].active = true)) : methodsIn(cat.key).forEach(nm => cfg[nm] && (cfg[nm].active = false))"> فعال</label>
              <label class="ck">بودجهٔ دسته: <input type="range" min="0.05" max="0.9" step="0.05" v-model.number="form.frac"> <b class="mono">{{ Math.round(form.frac*100) }}٪</b></label>
              <label v-if="methodsIn(cat.key).some(nm => metaOf(nm).sink)" class="ck">sink: <input type="number" min="0" max="16" :value="4" @change="setCat(cat.key, 'sink', Number($event.target.value))"></label>
              <label v-if="methodsIn(cat.key).some(nm => metaOf(nm).window)" class="ck">پنجره: <input type="number" min="1" max="64" :value="32" @change="setCat(cat.key, 'window', Number($event.target.value))"></label>
            </span>
          </div>
          <div class="cfg-rows">
            <div v-for="nm in methodsIn(cat.key)" :key="nm" class="cfg-row" :class="{ disabled: !cfg[nm]?.active }">
              <label class="ck"><input type="checkbox" v-model="cfg[nm].active">{{ nm === 'future_kl' ? 'روشِ ما ★' : nm }}</label>
              <label v-if="metaOf(nm).frac && nm !== 'future_kl'" class="ck per">
                <input type="checkbox" :checked="cfg[nm].frac != null" @change="$event.target.checked ? (cfg[nm].frac = form.frac) : (cfg[nm].frac = null)" title="از پیش‌فرضِ دسته جدا شود"> جدا
                <input v-if="cfg[nm].frac != null" type="range" min="0.05" max="0.9" step="0.05" v-model.number="cfg[nm].frac">
                <b v-if="cfg[nm].frac != null" class="mono">{{ Math.round(cfg[nm].frac*100) }}٪</b>
              </label>
              <label v-if="metaOf(nm).sink && nm !== 'future_kl'" class="ck per">sink <input type="number" min="0" max="16" v-model.number="cfg[nm].sink"></label>
              <label v-if="metaOf(nm).window && nm !== 'future_kl'" class="ck per">پنجره <input type="number" min="1" max="64" v-model.number="cfg[nm].window"></label>
              <span v-if="cat.key === 'ours'" class="muted small">— پارامترهای روش ما با قدم ۱ (m، سهم) تنظیم می‌شود</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <button class="go go2" :disabled="cmpBusy || !res" @click="runCompare">
      {{ cmpBusy ? '⏳ در حال اجرا روی GPU (روش‌های فعال × لایه‌های واقعی)…' : '▶ مقایسه با روش‌های فعال (' + activeMethods().length + ')' }}
    </button>
    <div v-if="cmp && cmp.error" class="err">خطا: {{ cmp.error }}</div>

    <template v-if="cmp && !cmp.error">
      <!-- A: agreement bars -->
      <h4 class="cmp-h">چقدر با نظرِ ما هم‌راستاست؟ <span class="small muted">(هم‌پوشانیِ توکن‌های مهم، Jaccard)</span></h4>
      <div class="agreetable">
        <div v-for="p in rankedAgreement" :key="p.method" class="agree-row"
             :class="{ ours: p.method === 'future_kl' }"
             :title="`${p.agree_inter} توکن مشترک از ${p.agree_uni} توکن`">
          <span class="ag-name" :class="{ ours: p.method === 'future_kl' }">{{ p.method === 'future_kl' ? 'روشِ ما ★' : p.method }}</span>
          <div class="ag-bar"><div class="ag-fill" :class="{ ours: p.method === 'future_kl' }" :style="{ width: p.agree_pct + '%' }"></div></div>
          <span class="ag-pct mono">{{ p.agree_pct }}٪</span>
          <span class="ag-sub mono small">{{ p.agree_inter }}/{{ p.agree_uni }}</span>
        </div>
      </div>

      <!-- B: the big matrix table -->
      <h4 class="cmp-h">جدولِ کامل: هر توکنِ ورودی × هر روش <span class="small muted">(✓ نگه‌داشتن · ✗ حذف · رنگ = اهمیت)</span></h4>
      <div class="matrix-wrap">
        <table class="matrix">
          <thead>
                      <tr>
                        <th class="m-token">توکنِ ورودی</th>
                        <th v-for="(p, mi) in matrixMethods()" :key="'h'+p.method" class="m-col"
                            :class="{ ours: p.method === 'future_kl', uniform: colIsUniform(mi) }"
                            :title="`${p.method} — بودجه ${p.frac_used != null ? Math.round(p.frac_used*100)+'٪' : '—'}${p.sink_used != null ? '، sink '+p.sink_used : ''}${p.window_used != null ? '، پنجره '+p.window_used : ''}`">
                          <span class="m-col-name">{{ p.method === 'future_kl' ? 'ما ★' : p.method }}</span>
                          <span v-if="colIsUniform(mi)" class="m-unif">{{ p.kept.every((k: boolean) => k) ? 'همه ✓' : 'همه ✗' }}</span>
                        </th>
                        <th class="m-vec">۵بُعد</th>
                      </tr>
                    </thead>
          <tbody>
            <tr v-for="t in matrixTokens()" :key="t.i" :class="{ sel: selCmpTok === t.i }" @click="selCmpTok = (selCmpTok === t.i ? null : t.i)">
              <td class="m-token"><span class="m-tok-text">{{ chip(t.text) }}</span><span class="m-tok-keep mono small">{{ t.keep_count }}/{{ matrixMethods().length }}</span></td>
              <td v-for="(p, mi) in matrixMethods()" :key="'c'+p.method"
                  class="m-cell" :class="{ kept: p.kept[t.i], ours: p.method === 'future_kl' }"
                  :style="p.kept[t.i] ? { background: `rgba(52,211,153,${(0.12 + p.imp[t.i]*0.6).toFixed(3)})` } : {}"
                  :title="`${p.method}: ${p.kept[t.i] ? 'نگه' : 'حذف'} — اهمیت ${p.imp[t.i]}`">
                <span v-if="p.kept[t.i]" class="c-yes">✓<small class="mono">{{ (p.imp[t.i]).toFixed(2) }}</small></span>
                                <span v-else class="c-no">✗</span>
                              </td>
                              <td class="m-vec">
                                <div class="vstrip" :title="vecTitle(t)">
                                  <span v-for="d in VEC_DIMS" :key="d.key" class="vseg"
                                        :style="{ height: (6 + vecOf(t)[d.key] * 18) + 'px', background: d.color }"
                                        :title="`${d.fa}: ${vecOf(t)[d.key].toFixed(3)}`"></span>
                                </div>
                              </td>
                            </tr>
          </tbody>
        </table>
      </div>
      <div class="legend">
        <span><i class="lg-keep"></i> نگه داشته شد (روشن‌تر = اهمیت بالاتر)</span>
        <span><i class="lg-evict"></i> حذف شد</span>
        <span>عدد زیر ✓ = اهمیتِ نرمال‌شده (۰ تا ۱) در آن روش</span>
        <span>ستونِ «ما ★» = روشِ Future-KL</span>
        <span>ستون‌های یکنواخت = همهٔ توکن‌ها را یکسان می‌گیرد</span>
      </div>

      <!-- C: selected token detail -->
      <div v-if="selCmpTokData()" class="cmp-detail">
        <div class="cd-head">
          <b>توکن «{{ chip(selCmpTokData().text) }}»:</b>
          <span class="verdict" :class="selCmpTokData().keep_count >= matrixMethods().length * 0.5 ? 'v-warn' : 'v-mild'">
            {{ selCmpTokData().keep_count }} از {{ matrixMethods().length }} روش آن را نگه می‌دارند
            <template v-if="!ourKeepSet().has(selCmpTokData().i)">· ما نه</template>
                        <template v-else>· ما هم ✓</template>
                      </span>
                    </div>
                    <!-- 5-dimensional feature vector -->
                    <div class="vec-panel">
                      <div class="vec-title">بردارِ ویژگیِ این توکن (۵ بُعد) <span class="muted small">— همه از اندازه‌گیریِ واقعیِ مدل</span></div>
                      <div class="vec-charts">
                        <div v-for="d in VEC_DIMS" :key="d.key" class="vec-chart" :title="d.hint">
                          <div class="vec-barwrap"><div class="vec-bar" :style="{ height: (vecOf(selCmpTokData())[d.key] * 100).toFixed(1) + '%', background: d.color }"></div></div>
                          <span class="vec-val mono">{{ vecOf(selCmpTokData())[d.key].toFixed(2) }}</span>
                          <span class="vec-name" :style="{ color: d.color }">{{ d.label }}</span>
                          <span class="vec-name-fa">{{ d.fa }}</span>
                        </div>
                      </div>
                    </div>
                    <div class="cd-grid">
                  <div v-for="p in matrixMethods()" :key="p.method"
               class="cd-cell" :class="{ ours: p.method === 'future_kl', kept: p.kept[selCmpTokData().i] }"
               :title="`اهمیت نرمال‌شده: ${p.imp[selCmpTokData().i]}`">
            <span class="cd-name">{{ p.method === 'future_kl' ? 'ما' : p.method }}</span>
            <span v-if="p.kept[selCmpTokData().i]" class="cd-yes">نگه ✓</span>
            <span v-else class="cd-no">حذف ✗</span>
            <div class="cd-minibar"><div :style="{ width: (p.imp[selCmpTokData().i] * 100).toFixed(0) + '%' }"></div></div>
          </div>
        </div>
      </div>
      <p v-else class="pick-hint">⬆️ روی هر سطر (توکن) بزن تا جزئیاتِ هر روش را ببینی.</p>
    </template>
  </div>


  <!-- ============ how it works (optional) ============ -->
  <details class="howto">
    <summary>نحوهٔ کار (فرمول‌ها)</summary>
    <div class="ht-body">
      <h4>قدم ۱ — تولید جواب</h4>
      <p>در هر مرحله، مدل توزیعِ احتمال روی لغت‌نامه می‌سازد و یک توکن انتخاب می‌کند:</p>
      <code>P(x<sub>k</sub> | x<sub>&lt;k</sub>, prompt) → token<sub>k</sub></code>

      <h4>قدم ۲ — سنجش اثر هر توکن (هستهٔ روش)</h4>
      <p>توکنِ i را کامل از پرامپت حذف می‌کنیم (موقعیتِ توکن‌های بعدی یکی کم می‌شود) و جواب را از نو تولید می‌کنیم. برای هر گامِ آیندهٔ k روی افقِ m (حداقل ۱۰۰ توکن؛ اگر مدل زودتر به EOS برسد، ادامه با EOS پُر می‌شود)، دگرگونیِ توزیع را می‌سنجیم:</p>
      <code>D[i,k] = KL( P<sub>مرجع</sub> ‖ P<sub>بدون-i</sub> )</code>
      <p>«اثر حذف»ِ توکنِ i مجموعِ همهٔ گام‌هایِ افقِ m است:</p>
      <code>importance(i) = Σ<sub>k=1..m</sub> D[i,k]  (m ≥ 100)</code>

      <h4>قدم ۳ — انتخاب توکن‌های مهم</h4>
      <p>توکن‌هایی با بیشترین «اثر حذف» نگه می‌مانند (به‌علاوهٔ چند توکنِ سینکِ اول):</p>
      <code>keep = argtop<sub>K</sub> importance(i) ∪ {sink}</code>
      <p class="muted small">این set نگه‌داشته‌شده، دقیقاً KV-cache‌ای است که باقی می‌ماند و بقیه تخلیه می‌شود.</p>
    </div>
  </details>
</div>
</template>

<style scoped>
.flowx { display: flex; flex-direction: column; gap: 20px; max-width: 1080px; }

.hero { background: linear-gradient(135deg, rgba(125,107,255,.12), rgba(34,211,238,.07));
  border: 1px solid var(--border); border-radius: 16px; padding: 22px 24px; }
.hero h1 { margin: 0 0 10px; font-size: 24px; }
.hero-sub { font-size: 15px; line-height: 2.1; margin: 0; }
.hero-sub b { color: var(--accent); font-family: var(--mono); }
.hero-note { margin: 10px 0 0; font-size: 12.5px; color: var(--muted); }

.shead { display: flex; gap: 14px; align-items: flex-start; margin-bottom: 14px; }
.snum { flex: 0 0 44px; height: 44px; border-radius: 12px; background: var(--accent);
  color: #0b0e17; font-size: 22px; font-weight: 800; display: flex; align-items: center; justify-content: center; }
.shead h2 { margin: 0 0 4px; font-size: 19px; }
.sdesc { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.9; max-width: 760px; }
.sdesc b { color: var(--fg); }

.lbl { font-size: 12px; color: var(--muted); display: block; margin: 12px 0 5px; }
.ta { width: 100%; font-family: inherit; font-size: 15px; padding: 12px; border-radius: 10px;
  background: var(--bg2); color: var(--fg); border: 1px solid var(--border); resize: vertical; }
.ta:focus { outline: 2px solid var(--accent); }

.params { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 12px; }
.params.sub { margin-top: 8px; }
.pbox { display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; color: var(--muted); min-width: 200px; }
.pbox.wide { min-width: 340px; }
.pbox select { padding: 7px 10px; border-radius: 8px; background: var(--bg2); color: var(--fg); border: 1px solid var(--border); }
.pbox input[type="range"] { accent-color: var(--accent); }
.pbox.chk { flex-direction: row; align-items: center; gap: 10px; color: var(--fg); }
.pbox.chk input { width: 18px; height: 18px; accent-color: var(--accent); }

.go { margin-top: 16px; width: 100%; padding: 14px; font-size: 16px; font-weight: 700;
  border-radius: 12px; border: none; cursor: pointer;
  background: linear-gradient(135deg, var(--accent), #7c5cff); color: #0b0e17; }
.go:disabled { opacity: .55; cursor: wait; }
.err { margin-top: 10px; color: var(--bad); background: rgba(248,113,113,.1); border: 1px solid var(--bad);
  padding: 8px 12px; border-radius: 8px; }

.genbox { margin-top: 16px; background: var(--bg2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
.genhead { display: flex; gap: 10px; align-items: baseline; margin-bottom: 10px; }
.gtoks { display: flex; flex-wrap: wrap; gap: 5px; direction: ltr; }
.gtok { font-family: var(--mono); font-size: 15px; padding: 6px 10px; border-radius: 8px;
  background: rgba(34,211,238,.13); border: 1px solid rgba(34,211,238,.35); color: var(--accent2, #22d7ee); white-space: pre; }

.tokrow-label { font-size: 12.5px; color: var(--muted); margin-bottom: 8px; }
.hint { color: var(--accent); }
.ptoks { display: flex; flex-wrap: wrap; gap: 4px; direction: ltr; }
.ptok { position: relative; direction: ltr; font-family: var(--mono); font-size: 13.5px; padding: 7px 9px;
  border-radius: 8px; cursor: pointer; white-space: pre; border: 1px solid transparent; transition: transform .06s; }
.ptok:hover { transform: translateY(-2px); border-color: var(--fg); }
.ptok.sel { outline: 2.5px solid #fff; outline-offset: 1px; }
.ptok.kept { box-shadow: inset 0 -3px 0 var(--good); }
.ptok.ghost { opacity: .45; }
.kstar { color: var(--good); font-style: normal; margin-left: 3px; font-size: 11px; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; font-size: 11.5px; color: var(--muted); align-items: center; }
.legend i { display: inline-block; width: 14px; height: 14px; border-radius: 4px; margin-inline-end: 5px; vertical-align: -2px; }
.legend .ks { color: var(--good); }

.beforeafter { margin-top: 16px; background: var(--bg2); border: 1px solid var(--accent);
  border-radius: 12px; padding: 14px 16px; }
.ba-head { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-bottom: 12px; font-size: 14.5px; }
.ba-title { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; width: 100%; }
.ba-txt { margin-bottom: 12px; padding: 10px 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; }
.ba-txt-row { display: flex; gap: 10px; align-items: baseline; padding: 4px 0; }
.ba-txt-row .ba-lab { flex: 0 0 150px; font-size: 12.5px; }
.ba-txt-row .txt { font-size: 14.5px; line-height: 1.9; white-space: pre-wrap; word-break: break-word; }
.seg { border-radius: 4px; padding: 1px 0; }
.refrow .seg.hit { background: rgba(251,191,36,.30); color: #fbbf24; text-decoration: line-through; }
.altrow .seg.hit { background: rgba(248,113,113,.28); color: #f87171; }
.d-old { background: rgba(251,191,36,.30); color: #fbbf24; padding: 0 5px; border-radius: 4px; }
.d-new { background: rgba(248,113,113,.28); color: #f87171; padding: 0 5px; border-radius: 4px; }
.tokdetail { margin-top: 4px; }
.tokdetail summary { cursor: pointer; font-size: 12.5px; color: var(--muted); padding: 6px 0; }
.tokdetail .ba-row { margin-top: 6px; }
.verdict { font-size: 13.5px; font-weight: 700; padding: 4px 10px; border-radius: 20px; }
.verdict.v-ok { background: rgba(52,211,153,.15); color: var(--good); }
.verdict.v-mild { background: rgba(125,107,255,.15); color: var(--accent); }
.verdict.v-warn { background: rgba(251,191,36,.15); color: var(--warn); }
.verdict.v-bad { background: rgba(248,113,113,.18); color: var(--bad); }
.ba-rows { display: flex; flex-direction: column; gap: 8px; }
.ba-nums { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: baseline; padding: 6px 10px; border: 1px solid var(--line, rgba(125, 107, 255, .25)); border-radius: 8px; background: rgba(125, 107, 255, .06); }
.ba-row { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; direction: ltr; }
.ba-lab { flex: 0 0 150px; font-size: 13px; font-weight: 600; color: var(--fg); }
.ba-lab.after { color: var(--warn); }
.rtok { direction: ltr; font-family: var(--mono); font-size: 14px; padding: 5px 8px; border-radius: 7px;
  background: rgba(255,255,255,.05); white-space: pre; min-width: 16px; text-align: center; }
.rtok.diff { background: rgba(248,113,113,.28); color: var(--bad); text-decoration: line-through; }
.red { color: var(--bad); font-weight: 700; }
.pick-hint { margin-top: 14px; font-size: 14px; color: var(--accent); }

.rankbig { margin-top: 14px; display: flex; flex-direction: column; gap: 6px; }
.rbrow { display: grid; grid-template-columns: 44px 140px 1fr 80px 70px; align-items: center; gap: 12px;
  padding: 8px 12px; border-radius: 10px; background: var(--bg2); border: 1px solid var(--border);
  cursor: pointer; transition: border-color .1s; }
.rbrow:hover { border-color: var(--accent); }
.rbrow.top { border-color: var(--good); background: rgba(52,211,153,.05); }
.rno { font-size: 12px; color: var(--muted); font-family: var(--mono); }
.rtok-lab { font-family: var(--mono); font-size: 14px; direction: ltr; text-align: left;
  max-width: 140px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar { height: 12px; background: var(--bg); border-radius: 6px; overflow: hidden; }
.barfill { height: 100%; background: linear-gradient(90deg, var(--accent), #a78bfa); border-radius: 6px; }
.rval { font-size: 12.5px; color: var(--muted); text-align: left; }
.rstar { color: var(--good); font-size: 12px; font-weight: 700; }

.howto { background: var(--bg2); border: 1px dashed var(--border); border-radius: 12px; padding: 6px 16px; }
.howto summary { cursor: pointer; padding: 10px 0; font-weight: 700; font-size: 14px; color: var(--muted); }

/* ---------- STEP 4: comparison ---------- */
.go2 { background: linear-gradient(135deg, #22d7ee, #7c5cff); margin-top: 0; }
.cmp-h { margin: 18px 0 8px; font-size: 15px; }
.agreetable { display: flex; flex-direction: column; gap: 5px; max-height: 460px; overflow: auto;
  border: 1px solid var(--border); border-radius: 10px; padding: 8px; }
.agree-row { display: grid; grid-template-columns: 170px 1fr 56px 84px; align-items: center; gap: 10px;
  padding: 5px 8px; border-radius: 8px; cursor: pointer; }
.agree-row:hover { background: rgba(125,107,255,.1); }
.agree-row.ours { background: rgba(52,211,153,.08); border: 1px solid rgba(52,211,153,.4); }
.ag-name { font-family: var(--mono); font-size: 13px; direction: ltr; text-align: left; }
.ag-name.ours { color: var(--good); font-weight: 700; }
.ag-bar { height: 14px; background: var(--bg); border-radius: 7px; overflow: hidden; }
.ag-fill { height: 100%; background: linear-gradient(90deg, #64748b, #a78bfa); border-radius: 7px; }
.ag-fill.ours { background: linear-gradient(90deg, #34d399, #6ee7b7); }
.ag-pct { font-size: 13px; font-weight: 700; }
.ag-sub { font-size: 11px; color: var(--muted); }

.cmp-tokwrap { display: flex; flex-wrap: wrap; gap: 4px; direction: ltr; margin-top: 6px; }
.cptok { position: relative; direction: ltr; font-family: var(--mono); font-size: 13.5px; padding: 7px 9px;
  border-radius: 8px; cursor: pointer; white-space: pre; background: rgba(255,255,255,.05);
  border: 1px solid transparent; transition: transform .06s; }
.cptok:hover { transform: translateY(-2px); border-color: var(--fg); }
.cptok.sel { outline: 2.5px solid #fff; outline-offset: 1px; }
.cptok.ours { box-shadow: inset 0 -3px 0 var(--good); }
.cptok.hot { background: rgba(251,191,36,.14); }
.cptok-n { position: absolute; top: -7px; left: -6px; font-size: 10px; font-weight: 800; font-style: normal;
  background: #1e2534; color: var(--muted); border: 1px solid var(--border);
  border-radius: 8px; padding: 0 4px; min-width: 16px; text-align: center; }
.cptok-n.hi { background: var(--warn); color: #1a1408; border-color: var(--warn); }

.cmp-detail { margin-top: 14px; background: var(--bg2); border: 1px solid var(--accent);
  border-radius: 12px; padding: 14px 16px; }
.cd-head { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-bottom: 12px; font-size: 14.5px; }
.cd-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 8px; }
.cd-cell { background: var(--bg); border: 1px solid var(--border); border-radius: 9px; padding: 8px 10px; }
.cd-cell.kept { border-color: rgba(52,211,153,.55); }
.cd-cell.ours { border-color: rgba(34,211,238,.6); }
.cd-name { display: block; font-family: var(--mono); font-size: 12px; direction: ltr; text-align: left;
  margin-bottom: 4px; color: var(--muted); }
.cd-yes { font-size: 12.5px; font-weight: 700; color: var(--good); }
.cd-no { font-size: 12.5px; color: var(--bad); }
.cd-minibar { height: 7px; background: var(--bg2); border-radius: 4px; overflow: hidden; margin-top: 6px; }
.cd-minibar div { height: 100%; background: var(--accent); border-radius: 4px; }

/* config panel */
.cfg { margin-top: 4px; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
.cfg-toggle { width: 100%; display: flex; align-items: center; gap: 10px; background: var(--bg2);
  border: none; color: var(--fg); font-size: 13.5px; font-weight: 700; padding: 10px 14px; cursor: pointer; text-align: right; }
.cfg-arrow { margin-inline-start: auto; color: var(--muted); }
.cfg-body { padding: 10px 14px 14px; background: var(--bg2); }
.cfg-note { line-height: 1.9; }
.cfg-cat { border-top: 1px dashed var(--border); padding-top: 8px; margin-top: 8px; }
.cfg-cat:first-child { border-top: none; margin-top: 2px; }
.cfg-cat-head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; font-size: 13.5px; }
.cfg-cat-knobs { display: flex; flex-wrap: wrap; gap: 10px 14px; margin-inline-start: auto; }
.ck { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--muted); }
.ck input[type="checkbox"] { width: 15px; height: 15px; accent-color: var(--accent); }
.ck input[type="range"] { width: 90px; accent-color: var(--accent); }
.ck input[type="number"] { width: 52px; padding: 2px 5px; border-radius: 6px; background: var(--bg);
  color: var(--fg); border: 1px solid var(--border); }
.ck.per input[type="range"] { width: 70px; }
.cfg-rows { display: flex; flex-direction: column; gap: 3px; margin-top: 5px; }
.cfg-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; padding: 3px 8px;
  border-radius: 7px; background: var(--bg); }
.cfg-row.disabled { opacity: .45; }
.cfg-row .ck { font-size: 12.5px; }
.cfg-row .ck b { color: var(--fg); }

/* matrix */
.matrix-wrap { overflow: auto; max-height: 520px; border: 1px solid var(--border); border-radius: 10px; margin-top: 6px; }
.matrix { border-collapse: separate; border-spacing: 0; font-size: 12.5px; min-width: 100%; }
.matrix thead th { position: sticky; top: 0; z-index: 2; background: var(--bg2); padding: 7px 6px;
  border-bottom: 1.5px solid var(--border); }
.matrix th.m-token { position: sticky; right: 0; z-index: 3; min-width: 110px; }
.m-col { min-width: 74px; text-align: center; }
.m-col.ours { background: rgba(52,211,153,.12); }
.m-col-name { display: block; font-family: var(--mono); font-size: 11px; direction: ltr;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.m-col.ours .m-col-name { color: var(--good); font-weight: 700; }
.m-unif { display: block; font-size: 9.5px; color: var(--muted); margin-top: 2px; }
.m-col.uniform .m-col-name { opacity: .55; }
.matrix tbody tr { cursor: pointer; }
.matrix tbody tr:hover td { background: rgba(125,107,255,.07); }
.matrix tbody tr.sel td { background: rgba(125,107,255,.14); }
.m-token { position: sticky; right: 0; background: var(--bg2); padding: 4px 8px; z-index: 1;
  white-space: nowrap; border-left: 1px solid var(--border); }
.m-tok-text { font-family: var(--mono); direction: ltr; display: inline-block; max-width: 90px;
  overflow: hidden; text-overflow: ellipsis; vertical-align: middle; }
.m-tok-keep { display: block; font-size: 10px; color: var(--muted); text-align: left; }
.m-cell { width: 100%; min-width: 70px; padding: 2px 3px; text-align: center; border-bottom: 1px solid rgba(255,255,255,.04); }
.m-cell.ours { border-left: 2px solid rgba(52,211,153,.5); border-right: 2px solid rgba(52,211,153,.5); }
.c-yes { color: var(--good); font-weight: 800; }
.c-yes small { display: block; font-size: 9.5px; color: rgba(255,255,255,.65); font-weight: 400; }
.c-no { color: var(--muted); opacity: .5; }
.lg-keep { display: inline-block; width: 12px; height: 12px; border-radius: 3px; background: rgba(52,211,153,.5); vertical-align: -2px; }
.lg-evict { display: inline-block; width: 12px; height: 12px; border-radius: 3px; background: rgba(255,255,255,.08); border: 1px solid var(--border); vertical-align: -2px; }

/* 5-dim per-token vector */
.m-vec { min-width: 64px; }
.matrix .m-vec { position: sticky; left: 0; z-index: 1; background: var(--bg2); border-right: 1px solid var(--border); }
.matrix thead .m-vec { z-index: 3; }
.m-vec th { text-align: center; font-size: 11px; color: var(--muted); }
.vstrip { display: flex; align-items: flex-end; gap: 2px; height: 26px; padding: 0 4px;
  background: rgba(255,255,255,.03); border-radius: 5px; }
.vseg { width: 9px; border-radius: 2px; min-height: 4px; }
.vec-panel { margin: 10px 0 14px; padding: 12px 14px; background: var(--bg);
  border: 1px solid var(--border); border-radius: 10px; }
.vec-title { font-size: 13.5px; font-weight: 700; margin-bottom: 10px; }
.vec-charts { display: flex; gap: 18px; flex-wrap: wrap; }
.vec-chart { display: flex; flex-direction: column; align-items: center; gap: 4px; width: 52px; }
.vec-barwrap { width: 22px; height: 74px; background: var(--bg2); border-radius: 5px;
  display: flex; align-items: flex-end; overflow: hidden; }
.vec-bar { width: 100%; border-radius: 5px; transition: height .2s; }
.vec-val { font-size: 11.5px; }
.vec-name { font-family: var(--mono); font-size: 11px; font-weight: 700; direction: ltr; }
.vec-name-fa { font-size: 10px; color: var(--muted); text-align: center; }
.ht-body { padding: 4px 0 16px; line-height: 2; font-size: 14px; }
.ht-body h4 { margin: 16px 0 4px; }
.ht-body code { display: inline-block; direction: ltr; font-family: var(--mono); background: rgba(125,107,255,.12);
  color: var(--accent); padding: 4px 10px; border-radius: 8px; margin: 6px 0; font-size: 13.5px; }

@media (max-width: 760px) {
  .rbrow { grid-template-columns: 34px 90px 1fr 60px; }
  .rstar { display: none; }
}
</style>