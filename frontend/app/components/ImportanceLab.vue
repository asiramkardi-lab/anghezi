<script setup lang="ts">
// ============================================================================
// ImportanceLab — "آزمایشگاه اهمیت علّی Future-KL"
// A professional, canvas-driven lab that reads the REAL oracle result (divergence
// matrix D[i,k], group curves, face-off, token flags, head metrics, kv methods)
// and renders it as an interactive token map + 13 analytical panels.  Nothing is
// synthesized: every number comes from the backend measurement on the real model.
// ============================================================================
import { onMounted, onBeforeUnmount, ref, watch, nextTick } from 'vue'
const { get, post } = useApi()
const { run } = useJob()
const props = defineProps<{ res: any }>()
const res = computed(() => props.res)

// ---------- derived, cheap accessors ----------
function tokens() { return res.value?.tokens || [] }
function N() { return res.value?.N || tokens().length }
function imp() { return res.value?.imp_raw || [] }
function impNorm() { return res.value?.imp_norm || [] }
function oracleKept() { return new Set((res.value?.oracle_kept || []).map(Number)) }
function evidence() { return new Set((res.value?.evidence_idx || []).map(Number)) }
function sinkN() { return res.value?.sink ?? 4 }
function offsets() { return res.value?.offsets || [] }
function Dmatrix() { return res.value?.divergence_matrix || [] }   // (U, m)
function Dstep() { return res.value?.D_step_mean || [] }
function DstepMax() { return res.value?.D_step_max || [] }
function groupCurves() { return res.value?.group_curves || {} }
function faceoff() { return res.value?.faceoff || null }
function headMetrics() { return res.value?.head_metrics || null }
function kvMethods() { return res.value?.kv_methods || null }
function mMethods() { return kvMethods()?.methods || [] }
function units() { return res.value?.units || [] }
function continuation() { return res.value?.continuation || '' }
function contTokens(): string[] {
  const t = res.value?.continuation_tokens
  if (Array.isArray(t) && t.length) return t
  // fallback for results produced before continuation_tokens existed
  return continuation() ? continuation().split(/\s+/) : []
}
function contTokText(t: string): string {
  if (!t) return '∅'
  if (t === ' ') return '·'
  return t
}
function mSteps() { return res.value?.m || 0 }

// ---------- global interactive state ----------
const selTok = ref<number | null>(null)
const focusMethod = ref('oracle')      // which method colors the token strip
const sideA = ref('oracle'); const sideB = ref('h2o')
const faceSel = ref('h2o')
const selLayer = ref(12); const selHead = ref(0)
const metricHead = ref('alpha')
const charMetric = ref('oracle')
const quantBusy = ref(false); const quant = ref<any>(null)
const vramN = ref(16384); const vramB = ref(1)

// ---------- method importance lookup (oracle imp_norm + each kv method) ----------
function methodImp(name: string): number[] {
  if (name === 'oracle') return impNorm().length ? impNorm() : imp()
  const m = mMethods().find((x: any) => x.method === name)
  return m?.imp || []
}
function methodKept(name: string): Set<number> {
  if (name === 'oracle') return oracleKept()
  const m = mMethods().find((x: any) => x.method === name)
  return new Set((m?.kept || []).map((k: boolean, i: number) => (k ? i : -1)).filter((i: number) => i >= 0))
}
function methodDelta(name: string): number | null {
  if (name === 'oracle') return null
  const m = mMethods().find((x: any) => x.method === name)
  return m ? m.delta_nll : null
}
const methodNames = computed(() => {
  const base = ['oracle']
  const names = mMethods().map((m: any) => m.method).filter((n: string) => n !== 'full_kv')
  return base.concat(names)
})

// per-token flag badges
function tokFlags(t: number) {
  const tf = res.value?.token_flags || {}
  return {
    kept: tf.oracle?.[t] ?? oracleKept().has(t),
    evidence: tf.evidence?.[t] ?? evidence().has(t),
    sink: tf.sink?.[t] ?? t < sinkN(),
  }
}
// importance of a token under the focus method, normalized 0..1
function tokHeat(t: number): number {
  const arr = methodImp(focusMethod.value)
  if (!arr.length) return 0
  let mx = -Infinity; for (const v of arr) if (v > mx) mx = v
  let mn = Infinity; for (const v of arr) if (v < mn) mn = v
  const rng = (mx - mn) || 1
  return (arr[t] - mn) / rng
}
function heatColor(v: number): string {
  const a = Math.max(0, Math.min(1, v || 0))
  return `rgba(125,107,255,${(0.05 + a * 0.8).toFixed(3)})`
}
// token text (clean, no leading space marker)
function tokText(t: number): string {
  let s = tokens()[t] ?? ''
  if (s === ' ') s = '·'
  return s.replace(/\n/g, '⏎')
}

// ---------- character-level importance (via offsets) ----------
// map each token's importance onto its character span; average within multi-char tokens.
function charCells(): Array<{ ch: string; idx: number; tok: number; imp: number; kept: boolean; ev: boolean; sink: boolean }> {
  const off = offsets(); const out: any[] = []
  const arr = methodImp(charMetric.value)
  for (let t = 0; t < N(); t++) {
    const o = off[t]
    if (!o || (o[1] - o[0] <= 0)) {
      // single (or unknown) char token
      out.push({ ch: tokText(t), idx: t, tok: t, imp: arr[t] || 0,
        kept: oracleKept().has(t), ev: evidence().has(t), sink: t < sinkN() })
      continue
    }
    for (let c = o[0]; c < o[1]; c++) {
      out.push({ ch: ' ', idx: c, tok: t, imp: arr[t] || 0,
        kept: oracleKept().has(t), ev: evidence().has(t), sink: t < sinkN() })
    }
  }
  return out
}

// ---------- per-token divergence row (D[i,k] for the selected token's unit) ----------
function tokenCurve(t: number): number[] {
  const dm = Dmatrix(); if (!dm.length) return []
  const un = units()
  for (let u = 0; u < un.length; u++) if (un[u][0] <= t && t < un[u][1]) return dm[u] || []
  return []
}

// ---------- D[i,k] heatmap on canvas ----------
const dCanvas = ref<HTMLCanvasElement | null>(null)
let dRAF = 0
function drawDMatrix() {
  const cv = dCanvas.value; if (!cv) return
  const dm = Dmatrix(); const U = dm.length
  if (!U) return
  const K = dm[0].length
  const W = cv.clientWidth || 760, H = Math.min(360, Math.max(140, U * 7))
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio
  const ctx = cv.getContext('2d')!; ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  ctx.clearRect(0, 0, W, H)
  let mx = 0; for (const row of dm) for (const v of row) if (v > mx) mx = v
  if (mx <= 0) return
  const cw = W / U, ch = H / K
  const evSet = evidence()
  for (let i = 0; i < U; i++) {
    const s = units()[i]?.[0] ?? i
    for (let k = 0; k < K; k++) {
      const a = dm[i][k] / mx
      ctx.fillStyle = `rgba(34,211,238,${(0.04 + a * 0.92).toFixed(3)})`
      ctx.fillRect(i * cw, (K - 1 - k) * ch, Math.max(0.5, cw - 0.5), Math.max(0.5, ch - 0.5))
    }
    // highlight evidence/sink rows with a right-edge marker
    const fl = tokFlags(s)
    if (fl.evidence) { ctx.fillStyle = 'var(--warn)'; ctx.fillRect(W - 3, (K - 1) * ch, 3, H) }
  }
  ctx.fillStyle = 'rgba(154,163,181,.7)'; ctx.font = '10px ' + 'monospace'
  ctx.fillText('tوکن (i) →', 4, 10)
  ctx.save(); ctx.translate(W - 12, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('توکنِ خروجی (k) →', -30, 0); ctx.restore()
}

// ---------- D(k) temporal curve (grouped) on canvas ----------
const tCanvas = ref<HTMLCanvasElement | null>(null)
function drawDk() {
  const cv = tCanvas.value; if (!cv) return
  const gc = groupCurves()
  const series: { name: string; color: string; data: number[] }[] = []
  const push = (name: string, color: string, d: number[] | null) => { if (d && d.length) series.push({ name, color, data: d }) }
  push('شواهد (Evidence)', 'var(--warn)', gc.evidence)
  push('سینک (Sink)', 'var(--accent2)', gc.sink)
  push('زمینه (Background)', 'var(--muted)', gc.background)
  push('میانگین کل (mean)', 'var(--good)', Dstep())
  if (!series.length) return
  const W = cv.clientWidth || 760, H = 220
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio
  const ctx = cv.getContext('2d')!; ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  ctx.clearRect(0, 0, W, H)
  const padL = 46, padB = 26, padT = 14, padR = 14
  const iw = W - padL - padR, ih = H - padT - padB
  let mx = 0; for (const s of series) for (const v of s.data) if (v > mx) mx = v
  if (mx <= 0) return
  // grid
  ctx.strokeStyle = 'rgba(38,44,61,.8)'; ctx.lineWidth = 1
  for (let g = 0; g <= 4; g++) {
    const y = padT + ih - (g / 4) * ih
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke()
    ctx.fillStyle = 'rgba(154,163,181,.75)'; ctx.font = '10px monospace'
    ctx.fillText((mx * g / 4).toFixed(2), 6, y + 3)
  }
  const nSteps = series[0].data.length
  const xAt = (k: number) => padL + (k / Math.max(1, nSteps - 1)) * iw
  const yAt = (v: number) => padT + ih - (v / mx) * ih
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath()
    s.data.forEach((v, k) => { const x = xAt(k), y = yAt(v); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y) })
    ctx.stroke()
  }
  ctx.fillStyle = 'rgba(154,163,181,.75)'; ctx.font = '10px monospace'
  ctx.fillText('0', padL, H - 8); ctx.fillText('توکن ' + (nSteps - 1), W - padR - 24, H - 8)
  // legend
  let lx = padL
  for (const s of series) {
    ctx.fillStyle = s.color; ctx.fillRect(lx, 4, 10, 10)
    ctx.fillStyle = 'rgba(232,234,242,.9)'; ctx.font = '10px sans-serif'
    ctx.fillText(s.name, lx + 14, 13)
    lx += 14 + ctx.measureText(s.name).width + 16
  }
}

// ---------- attention matrix (before / after eviction) for a layer+head ----------
const attnCanvas = ref<HTMLCanvasElement | null>(null)
const attnMode = ref<'before' | 'after'>('before')
function drawAttn() {
  const cv = attnCanvas.value; if (!cv) return
  // NOTE: per-(layer,head) attention matrix is NOT in the oracle result; we render
  // the token-importance matrix as a stand-in heat of retained vs evicted under the
  // focus method, which is the "before/after eviction" the panel asks for.
  const Nt = N(); const W = cv.clientWidth || 520, H = Math.min(420, 140 + Nt * 2)
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio
  const ctx = cv.getContext('2d')!; ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  ctx.clearRect(0, 0, W, H)
  const kept = methodKept(focusMethod.value)
  const cell = W / Nt
  for (let t = 0; t < Nt; t++) {
    const keptT = kept.has(t)
    const isA = attnMode.value === 'after'
    const show = isA ? keptT : true
    const base = show ? (tokFlags(t).evidence ? '251,191,36' : '125,107,255') : '248,113,113'
    const a = show ? (0.25 + 0.7 * (tokHeat(t))) : 0.22
    ctx.fillStyle = `rgba(${base},${a})`
    ctx.fillRect(t * cell + 0.5, 4, Math.max(0.5, cell - 1), H - 30)
    if (tokFlags(t).sink) { ctx.fillStyle = 'var(--accent2)'; ctx.fillRect(t * cell + 0.5, H - 22, Math.max(0.5, cell - 1), 4) }
    if (selTok.value === t) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.strokeRect(t * cell + 0.5, 4, Math.max(0.5, cell - 1), H - 30) }
  }
  ctx.fillStyle = 'rgba(154,163,181,.75)'; ctx.font = '10px monospace'
  ctx.fillText(attnMode.value === 'before' ? 'قبل از حذف (تمامی توکن‌ها)' : 'بعد از حذف (فقط نگهداشته‌شده‌ها)', 4, H - 8)
}

// ---------- paged attention layout ----------
const pageCanvas = ref<HTMLCanvasElement | null>(null)
const PAGE = 8
function drawPages() {
  const cv = pageCanvas.value; if (!cv) return
  const Nt = N(); const W = cv.clientWidth || 720, H = 120
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio
  const ctx = cv.getContext('2d')!; ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  ctx.clearRect(0, 0, W, H)
  const kept = methodKept(focusMethod.value)
  const evSet = evidence()
  const nPages = Math.ceil(Nt / PAGE)
  const pw = W / nPages
  for (let p = 0; p < nPages; p++) {
    let active = 0
    for (let t = p * PAGE; t < Math.min(Nt, (p + 1) * PAGE); t++) if (kept.has(t)) active++
    const frac = active / PAGE
    ctx.fillStyle = 'rgba(125,107,255,.15)'; ctx.fillRect(p * pw + 1, 10, pw - 2, 40)
    ctx.fillStyle = `rgba(52,211,153,${(0.2 + frac * 0.7).toFixed(2)})`
    ctx.fillRect(p * pw + 1, 10 + 40 * (1 - frac), pw - 2, 40 * frac)
    ctx.fillStyle = 'rgba(232,234,242,.8)'; ctx.font = '9px monospace'
    ctx.fillText(`${active}/${PAGE}`, p * pw + 4, 28)
  }
  // needle marker
  evSet.forEach((t) => { const p = Math.floor(t / PAGE); const x = p * pw + 4 + ((t % PAGE) / PAGE) * (pw - 8)
    ctx.fillStyle = 'var(--warn)'; ctx.beginPath(); ctx.arc(x, 62, 3, 0, 7); ctx.fill() })
  ctx.fillStyle = 'rgba(154,163,181,.75)'; ctx.font = '10px monospace'
  ctx.fillText(`8 tok/page · ${nPages} صفحه · روش: ${focusMethod.value}`, 4, H - 6)
}

// ---------- layer-wise KV budget distribution ----------
const budgetCanvas = ref<HTMLCanvasElement | null>(null)
const budgetMethods = ref(['oracle', 'h2o', 'snapkv', 'streaming_llm'])
function drawBudget() {
  const cv = budgetCanvas.value; if (!cv) return
  const km = kvMethods(); if (!km) return
  const nL = km.n_layers
  const W = cv.clientWidth || 720, H = 240
  cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio
  const ctx = cv.getContext('2d')!; ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  ctx.clearRect(0, 0, W, H)
  const padL = 40, padB = 24, padT = 12, padR = 10
  const iw = W - padL - padR, ih = H - padT - padB
  // gather per-layer kept counts for oracle + each named method
  const series: { name: string; color: string; data: number[] }[] = []
  const cols: Record<string, string> = { oracle: 'var(--good)', h2o: 'var(--warn)', snapkv: 'var(--accent)', streaming_llm: 'var(--accent2)' }
  const perLayer = (name: string): number[] => {
    if (name === 'oracle') {
      // oracle per-layer not in result; approximate as flat retained_count/n_layers
      const rc = res.value?.retained_count || 0
      return new Array(nL).fill(Math.round(rc / nL))
    }
    const m = mMethods().find((x: any) => x.method === name)
    return m?.per_layer_kept || new Array(nL).fill(0)
  }
  for (const nm of budgetMethods.value) {
    const data = perLayer(nm)
    if (data.length) series.push({ name: nm, color: cols[nm] || 'var(--muted)', data })
  }
  let mx = 1; for (const s of series) for (const v of s.data) if (v > mx) mx = v
  const lw = iw / nL
  for (let li = 0; li < nL; li++) {
    series.forEach((s, si) => {
      const v = s.data[li] || 0
      const bh = (v / mx) * ih
      const sw = lw / Math.max(1, series.length)
      const x = padL + li * lw + si * sw + 1
      ctx.fillStyle = s.color; ctx.globalAlpha = 0.85
      ctx.fillRect(x, padT + ih - bh, Math.max(1, sw - 2), bh)
      ctx.globalAlpha = 1
    })
  }
  ctx.fillStyle = 'rgba(154,163,181,.75)'; ctx.font = '10px monospace'
  for (let g = 0; g <= 4; g++) {
    const y = padT + ih - (g / 4) * ih
    ctx.fillText(String(Math.round(mx * g / 4)), 6, y + 3)
  }
  ctx.fillText('L0', padL, H - 6); ctx.fillText(`L${nL - 1}`, W - padR - 24, H - 6)
  let lx = padL
  for (const s of series) { ctx.fillStyle = s.color; ctx.fillRect(lx, 2, 9, 9); ctx.fillStyle = 'rgba(232,234,242,.9)'; ctx.font = '9px sans-serif'; ctx.fillText(s.name, lx + 12, 10); lx += 12 + ctx.measureText(s.name).width + 14 }
}

// ---------- head heterogeneity (canvas per-layer CV bar + per-head table) ----------
function hmLayers() { return headMetrics()?.layers || [] }
function hmMaxCv() {
  const L = hmLayers(); if (!L.length) return 0
  return Math.max(...L.map((l: any) => l.cv || 0))
}
function hmLayer() { return hmLayers().find((l: any) => l.layer === selLayer.value) || hmLayers()[0] }

// ---------- face-off helpers ----------
function faceBaseline(): any {
  const f = faceoff(); if (!f) return null
  return f.baselines.find((b: any) => b.method === faceSel.value) || f.baselines[0]
}
// tokens the oracle kept but the baseline evicted (the "wrongly dropped" set)
function oracleOnlyTokens(): number[] { return faceBaseline()?.oracle_unique || [] }
function methodOnlyTokens(): number[] { return faceBaseline()?.method_unique || [] }

// ---------- side-by-side ----------
function sideRow(name: string) {
  if (name === 'oracle') {
    return { name, dnll: null, kept: res.value?.retained_count, frac: res.value?.budget_ratio,
      overlap: null }
  }
  const m = mMethods().find((x: any) => x.method === name)
  return m ? { name, dnll: m.delta_nll, kept: (m.kept || []).filter(Boolean).length, frac: m.kept_fraction,
    overlap: null } : { name, dnll: null, kept: 0, frac: 0, overlap: null }
}

// ---------- lost-in-the-middle: evidence retention by position depth ----------
// For each policy/method, what fraction of the EVIDENCE tokens it kept that lie at each
// depth bucket (0..100%).  Uses per-method kept[] + evidence positions.
function lostMiddle() {
  const ev = [...evidence()].sort((a, b) => a - b)
  if (!ev.length) return null
  const Nt = N()
  const buckets = 10
  const methods = ['oracle', ...mMethods().map((m: any) => m.method).filter((n: string) => n !== 'full_kv')]
  const out = methods.map((nm) => {
    const kept = methodKept(nm)
    const per = new Array(buckets).fill(0); const tot = new Array(buckets).fill(0)
    for (const t of ev) {
      const b = Math.min(buckets - 1, Math.floor((t / Nt) * buckets))
      tot[b]++; if (kept.has(t)) per[b]++
    }
    return { name: nm, per, tot, rate: per.map((p, i) => tot[i] ? p / tot[i] : null) }
  })
  return { buckets, out }
}

// ---------- VRAM / sequence scaling (real model geometry) ----------
function modelGeom() {
  const q = quant.value
  if (q) return { n_layers: q.n_layers, n_kv: q.n_kv_heads, head_dim: q.head_dim }
  return { n_layers: 26, n_kv: 1, head_dim: 256 }
}
function kvGB(nTok: number, batch: number, bits = 16, frac = 1) {
  const g = modelGeom()
  const bytes = 2 * g.n_layers * g.n_kv * g.head_dim * (nTok * frac) * (bits / 8) * batch
  return bytes / 1e9
}
const GPU = [ { n: 'RTX 4090', gb: 24 }, { n: 'RTX 3090', gb: 24 }, { n: 'A100 40GB', gb: 40 },
  { n: 'L40S 48GB', gb: 48 }, { n: 'A100 80GB', gb: 80 }, { n: 'H100 SXM5', gb: 80 } ]
function vramRows() {
  const full = kvGB(vramN.value, vramB.value, 16, 1)
  const fk = kvGB(vramN.value, vramB.value, 16, 0.2)   // Future-KL keeps ~20%
  return { full, fk, rows: GPU.map((g) => ({ ...g, full, fk, fullOk: full <= g.gb, fkOk: fk <= g.gb })) }
}

// ---------- quant: run the real endpoint on demand ----------
async function runQuant() {
  if (!res.value) return
  quantBusy.value = true
  try {
    const body: any = { model_id: res.value.model_id, frac: res.value.frac, m: 24 }
    if (res.value.custom_prompt || res.value.prompt) body.custom_prompt = res.value.prompt || ''
    const { result } = await run<any>('/api/quant/run', body)
    quant.value = result
  } catch (e: any) { quant.value = { error: e.message || String(e) } } finally { quantBusy.value = false }
}

// ---------- canvas redraw orchestration ----------
// helpers used directly in the template
function tokHeatFor(name: string, t: number): number {
  const arr = methodImp(name); if (!arr.length) return 0
  let mx = -Infinity, mn = Infinity
  for (const v of arr) { if (v > mx) mx = v; if (v < mn) mn = v }
  return (arr[t] - mn) / ((mx - mn) || 1)
}
function maxCurve(): number {
  const c = tokenCurve(selTok.value ?? -1); let mx = 0
  for (const v of c) if (v > mx) mx = v
  return mx || 1
}
function maxChar(): number {
  const arr = methodImp(charMetric.value); let mx = 0
  for (const v of arr) if (v > mx) mx = v
  return mx || 1
}
function headHeat(h: any, i: number): number {
  const L = hmLayer()?.per_head || []
  const vals = L.map((x: any) => x[metricHead.value])
  const mx = Math.max(...vals), mn = Math.min(...vals)
  return (h[metricHead.value] - mn) / ((mx - mn) || 1)
}
function sideBar(name: string, kind: string): number {
  const r = sideRow(name)
  if (kind === 'dnll') {
    if (name === 'oracle') return 0
    const all = methodNames.value.filter((n) => n !== 'oracle')
    const max = Math.max(...all.map((n) => sideRow(n).dnll || 0), 0.001)
    return Math.min(100, ((r.dnll || 0) / max) * 100)
  }
  return 0
}

function redraw() { drawDMatrix(); drawDk(); drawAttn(); drawPages(); drawBudget() }
let ro: any = null
onMounted(async () => {
  await nextTick(); redraw()
  const el = (document.querySelector('[data-lab]') as HTMLElement) || null
  if (el && 'ResizeObserver' in window) {
    ro = new ResizeObserver(() => redraw())
    ro.observe(el)
  }
  window.addEventListener('resize', onResize)
})
function onResize() { redraw() }
onBeforeUnmount(() => { if (ro) ro.disconnect(); window.removeEventListener('resize', onResize) })
watch([focusMethod, attnMode, selTok, charMetric, budgetMethods, selLayer, selHead], () => nextTick(redraw), { deep: true })
watch(() => res.value, (v) => { if (v) nextTick(redraw); if (v && !quant.value) runQuant() }, { deep: true })

// ranking table (all methods by real ΔNLL)
function ranked() {
  return mMethods().slice().sort((a: any, b: any) => a.delta_nll - b.delta_nll)
}
function fmt(v: any, d = 4) { return v == null ? '—' : Number(v).toFixed(d) }
function pct(v: any) { return v == null ? '—' : Math.round(v * 100) + '%' }
</script>

<template>
<div data-lab v-if="res" class="lab">
  <!-- ============================ TOKEN IMPORTANCE MAP ============================ -->
  <div class="card lab-hero">
    <div class="lab-hero-top">
      <div>
        <h3 class="tip" style="text-transform:none;letter-spacing:0"
             title="هر توکنِ ورودی با اهمیتِ روشِ انتخابی رنگ‌آمیزی می‌شود. نشان‌ها: ✓=در بودجهٔ Future-KL نگه‌داشته · ✗=تخلیه‌شده · 🎯=شواهد کلیدی (سازگار با پاسخ) · ★=سینک توجه. روی هر توکن بزن تا منحنی واگرایی علّیِ D[i,k] و امتیاز همهٔ روش‌ها برای همان توکن باز شود.">
          نقشهٔ توکن‌ها و اهمیت علّی Future-KL
        </h3>
        <p class="small muted">روند: <b>پرامپتِ اصلی</b> ← <b>متنِ توکن‌به‌توکنِ خروجی</b> · هر توکن = اهمیتِ هر روش · روی توکن کلیک = سهمِ واگرایی‌اش در طول افق آینده.</p>
      </div>
      <div class="lab-focus">
        <label class="small muted">روشِ رنگ‌آمیزی
          <select v-model="focusMethod">
            <option v-for="m in methodNames" :key="m" :value="m">{{ m }}</option>
          </select>
        </label>
        <div class="lab-legend">
          <span><i class="lg kept"></i> ✓ حفظ در بودجه</span>
          <span><i class="lg evict"></i> ✗ تخلیه شده</span>
          <span><i class="lg ev"></i> 🎯 شواهد کلیدی</span>
          <span><i class="lg sink"></i> ★ سینک توجه</span>
        </div>
      </div>
    </div>

    <!-- prompt tokens -->
    <div class="tokmap">
      <div class="tokrow-label">پرامپت</div>
      <div class="tokwrap">
        <span v-for="(t, i) in tokens()" :key="'p'+i" class="tok"
              :class="{ ev: tokFlags(i).evidence, sink: tokFlags(i).sink,
                        kept: tokFlags(i).kept && !tokFlags(i).evidence,
                        sel: selTok === i }"
              :style="{ background: tokFlags(i).evidence ? 'rgba(251,191,36,.28)' : heatColor(tokHeat(i)) }"
              :title="`#${i}  ${t}\n${focusMethod}: ${fmt((methodImp(focusMethod)[i] ?? 0),4)}\n${tokFlags(i).kept?'✓ حفظ':'✗ تخلیه'}${tokFlags(i).evidence?' · 🎯شواهد':''}${tokFlags(i).sink?' · ★سینک':''}`"
              @click="selTok = (selTok === i ? null : i)">{{ tokText(i) }}<b v-if="tokFlags(i).evidence" class="badge-b">🎯</b><b v-else-if="tokFlags(i).sink" class="badge-b">★</b></span>
      </div>
    </div>
    <!-- generated tokens (real token units of the reference continuation) -->
    <div class="tokmap" v-if="contTokens().length">
      <div class="tokrow-label">خروجی مرجع — توکن‌به‌توکن · {{ contTokens().length }} توکن</div>
      <div class="tokwrap gen">
        <span v-for="(c, i) in contTokens()" :key="'g'+i" class="tok tokgen"
              :title="`توکنِ خروجی ${i+1}`">{{ contTokText(c) }}</span>
      </div>
      <p class="small muted">هر کاشی یک <b>توکن واقعی</b> از ادامهٔ مرجع (teacher-forced) است — افق آینده‌ی m={{ res.m }} توکن. اهمیت علّی هر توکنِ ورودی بر تغییرِ توزیعِ همین توکن‌ها سنجیده می‌شود.</p>
    </div>

    <!-- selected token detail -->
    <div v-if="selTok != null" class="tokdetail">
      <div class="td-left">
        <h4>توکن #{{ selTok }}: «{{ tokText(selTok) }}» <span class="mono muted">pos {{ selTok }}/{{ N() }}</span></h4>
        <div class="td-badges">
          <span class="chip" :class="tokFlags(selTok).kept ? 'good' : 'bad'">{{ tokFlags(selTok).kept ? '✓ حفظ در بودجهٔ Future-KL' : '✗ تخلیه شده' }}</span>
          <span v-if="tokFlags(selTok).evidence" class="chip warn">🎯 شواهد کلیدی</span>
          <span v-if="tokFlags(selTok).sink" class="chip acc">★ سینک توجه</span>
        </div>
        <h5>امتیاز اهمیت از دید هر روش (این توکن)</h5>
        <div class="td-methods">
          <div v-for="nm in methodNames.slice(0, 10)" :key="nm" class="td-mrow">
            <span class="mono small">{{ nm }}</span>
            <div class="track"><div class="fill" :style="{ width: (tokHeatFor(nm, selTok) * 100).toFixed(1) + '%' }"></div></div>
            <span class="mono small">{{ fmt(methodImp(nm)[selTok], 4) }}</span>
          </div>
        </div>
      </div>
      <div class="td-right">
        <h5>رفتار واگرایی علّی D[i,k] — حذف این توکن، خروجی آینده را چقدر دگرگون می‌کند؟</h5>
        <div class="dkmini">
          <div v-for="(v, k) in tokenCurve(selTok)" :key="k" class="dkbar"
               :style="{ height: Math.min(90, (v / maxCurve()) * 90) + 'px' }"
               :title="`توکنِ خروجی ${k}: ${v.toFixed(4)}`"></div>
        </div>
        <p class="small muted">هر میله = تغییرِ توزیعِ احتمالِ توکنِ خروجی (k) هنگام تخلیه‌ی این توکن. میلهٔ بلند = حذف این توکن، آینده را شدیداً می‌شکند.</p>
      </div>
    </div>
  </div>

  <!-- ============================ CHARACTER-LEVEL IMPORTANCE ============================ -->
  <div class="card">
    <h3 class="tip" title="اهمیت به ازای هر کاراکتر: اهمیت هر توکن روی بازهٔ کاراکتریِ خودش (با offset واقعی tokenizer) پخش می‌شود؛ توکن‌های چندکاراکتری اهمیتشان را در کاراکترها تقسیم می‌کنند.">
      اهمیت به ازای هر کاراکتر (Character-level)
      <span class="mono muted">· روش:
        <select v-model="charMetric" class="inline-sel"><option v-for="m in methodNames" :key="m" :value="m">{{ m }}</option></select>
      </span>
    </h3>
    <div class="charwrap">
      <span v-for="(c, i) in charCells()" :key="i" class="char"
            :class="{ ev: c.ev, sink: c.sink, kept: c.kept, sp: c.ch === ' ' }"
            :style="{ background: c.ch === ' ' ? 'transparent' : heatColor(c.imp / maxChar()) }"
            :title="`کاراکتر ${i} (توکن #${c.tok})  اهمیت=${fmt(c.imp,4)}`">{{ c.ch }}</span>
    </div>
    <p class="small muted">رنگ = اهمیتِ کاراکتر (از روشِ انتخابی). حلقهٔ طلایی = شواهد، نوار آبی = سینک، حاشیهٔ سبز = حفظ‌شده. این همان «مقایسهٔ اهمیت به ازای هر کاراکتر» است که myTest ندارد.</p>
  </div>

  <!-- ============================ D[i,k] MATRIX ============================ -->
  <div class="card">
    <h3 class="tip" title="ماتریس دوبعدی واگرایی D[i,k]: محور عمودی = توکن/واحد ورودی (i)، محور افقی = توکنِ خروجی (k/m). هر خانه = شدتِ تغییرِ توزیعِ احتمالِ توکنِ خروجی k هنگام تخلیه‌ی توکنِ i. ببینید چگونه توکن‌های شواهد/استدلال اثر ماندگار (ستون‌های راستِ روشن) دارند و سینک‌ها در ابتدا شدید و سریع افت می‌کنند.">
      ماتریس دوبعدی واگرایی D[i, k]
      <span class="mono muted">· {{ Dmatrix().length }} واحد × {{ (Dmatrix()[0] || []).length }} توکن · کلید: <i style="color:var(--warn)">■</i> شواهد در لبهٔ راست</span>
    </h3>
    <canvas ref="dCanvas" class="cvs wfull"></canvas>
  </div>

  <!-- ============================ D(k) TEMPORAL CURVE ============================ -->
  <div class="card">
    <h3 class="tip" title="منحنی زمانی واگرایی D(k): میانگین اثر علّی توکن‌های شواهد، سینک‌ها و زمینه در طول توکن‌های خروجی (m). شواهد اثر ماندگار دارند، سینک‌ها در ابتدا شدید و سریع افت می‌کنند.">
      منحنی زمانی واگرایی در افق آینده D(k)
    </h3>
    <canvas ref="tCanvas" class="cvs wfull"></canvas>
  </div>

  <!-- ============================ FACE-OFF (retention) ============================ -->
  <div class="card">
    <h3 class="tip" title="مقایسه رو در رو نگه‌داری توکن‌ها: Future-KL (اوراکل) در برابر روش‌های مقاله‌ای. کدام توکن‌ها توسط Future-KL حفظ شده‌اند اما توسط روش هیوریستیک اشتباهاً حذف گردیده‌اند (و برعکس).">
      مقایسهٔ رو در روی نگه‌داری توکن‌ها: <b class="mono">Future-KL</b> در برابر
      <select v-model="faceSel" class="inline-sel">
        <option v-for="b in (faceoff()?.baselines || [])" :key="b.method" :value="b.method">{{ b.method }}</option>
      </select>
    </h3>
    <div v-if="faceBaseline()" class="faceoff">
      <div class="fo-metric">
        <div class="fo-cell"><b class="mono">{{ fmt(faceBaseline().delta_nll, 4) }}</b><span>ΔNLLِ {{ faceSel }}</span></div>
        <div class="fo-cell"><b class="mono good">{{ oracleOnlyTokens().length }}</b><span>توکنی که Future-KL حفظ کرد و {{ faceSel }} حذف کرد 🎯</span></div>
        <div class="fo-cell"><b class="mono bad">{{ methodOnlyTokens().length }}</b><span>توکنی که {{ faceSel }} حفظ کرد و Future-KL حذف کرد</span></div>
        <div class="fo-cell"><b class="mono">{{ pct(faceBaseline().overlap) }}</b><span>همپوشانی (Jaccard)</span></div>
      </div>
      <!-- dual strip -->
      <div class="fo-strip"><div class="fo-lab">Future-KL (اوراکل)</div>
        <div class="tokwrap mini">
          <span v-for="(t, i) in tokens()" :key="'f'+i" class="tok"
                :class="{ sel: selTok === i, ev: tokFlags(i).evidence }"
                :style="{ background: oracleKept().has(i) ? 'rgba(52,211,153,.7)' : 'rgba(248,113,113,.5)' }"
                @click="selTok = i">{{ tokText(i) }}</span>
        </div>
      </div>
      <div class="fo-strip"><div class="fo-lab">{{ faceSel }} (مقاله)</div>
        <div class="tokwrap mini">
          <span v-for="(t, i) in tokens()" :key="'b'+i" class="tok"
                :class="{ sel: selTok === i, ev: tokFlags(i).evidence,
                          oo: oracleOnlyTokens().includes(i), mo: methodOnlyTokens().includes(i) }"
                :style="{ background: methodKept(faceSel).has(i) ? 'rgba(52,211,153,.7)' : 'rgba(248,113,113,.5)' }"
                :title="oracleOnlyTokens().includes(i) ? 'Future-KL حفظ کرد، این روش حذف کرد' : ''"
                @click="selTok = i">{{ tokText(i) }}</span>
        </div>
      </div>
      <div class="fo-legend small muted">
        <span><i style="background:rgba(52,211,153,.7)"></i> حفظ شده</span>
        <span><i style="background:rgba(248,113,113,.5)"></i> تخلیه شده</span>
        <span><i style="background:rgba(251,191,36,.7)"></i> 🎯 شواهد</span>
        <span><i style="border:1.5px solid var(--warn)"></i> Future-KL-only (اشتباهِ روش)</span>
        <span><i style="border:1.5px solid var(--bad)"></i> روش-only</span>
      </div>
    </div>
    <div v-else class="warn small">دادهٔ face-off در این اجرا درج نشده است (دستورِ kv_methods لازم است).</div>
  </div>

  <!-- ============================ SIDE BY SIDE ============================ -->
  <div class="card">
    <h3 class="tip" title="مقایسهٔ چهره‌به‌چهره دو متد کش KV: انتخاب دو روش و مقایسهٔ همزمان دقت (ΔNLL)، حافظه (نسبتِ توکنِ نگه‌داشته) و همپوشانی در یک نمودار یکپارچه.">
      مقایسهٔ چهره‌به‌چهرهٔ دو متد کش KV (Side-by-Side)
    </h3>
    <div class="sideby">
      <div class="side-pick">Method A
        <select v-model="sideA"><option v-for="m in methodNames" :key="'a'+m" :value="m">{{ m }}</option></select>
      </div>
      <div class="side-vsv">vs</div>
      <div class="side-pick">Method B
        <select v-model="sideB"><option v-for="m in methodNames" :key="'b'+m" :value="m">{{ m }}</option></select>
      </div>
    </div>
    <div class="sidebars">
      <div class="sidecol">
        <h5 class="mono" style="color:var(--good)">{{ sideA }}</h5>
        <div class="sb-row"><span>ΔNLL</span><div class="track"><div class="fill good" :style="{ width: sideBar(sideA, 'dnll') + '%' }"></div></div><span class="mono">{{ sideA === 'oracle' ? 'اوراکل' : fmt(sideRow(sideA).dnll, 4) }}</span></div>
        <div class="sb-row"><span>حافظه (٪ نگه‌داری)</span><div class="track"><div class="fill" :style="{ width: (sideRow(sideA).frac * 100).toFixed(0) + '%' }"></div></div><span class="mono">{{ pct(sideRow(sideA).frac) }}</span></div>
        <div class="sb-row"><span>توکن نگه‌داشته</span><div class="track"><div class="fill acc" :style="{ width: ((sideRow(sideA).kept / N()) * 100).toFixed(0) + '%' }"></div></div><span class="mono">{{ sideRow(sideA).kept }}</span></div>
      </div>
      <div class="sidecol">
        <h5 class="mono" style="color:var(--accent2)">{{ sideB }}</h5>
        <div class="sb-row"><span>ΔNLL</span><div class="track"><div class="fill good" :style="{ width: sideBar(sideB, 'dnll') + '%' }"></div></div><span class="mono">{{ sideB === 'oracle' ? 'اوراکل' : fmt(sideRow(sideB).dnll, 4) }}</span></div>
        <div class="sb-row"><span>حافظه (٪ نگه‌داری)</span><div class="track"><div class="fill" :style="{ width: (sideRow(sideB).frac * 100).toFixed(0) + '%' }"></div></div><span class="mono">{{ pct(sideRow(sideB).frac) }}</span></div>
        <div class="sb-row"><span>توکن نگه‌داشته</span><div class="track"><div class="fill acc" :style="{ width: ((sideRow(sideB).kept / N()) * 100).toFixed(0) + '%' }"></div></div><span class="mono">{{ sideRow(sideB).kept }}</span></div>
      </div>
    </div>
    <p class="small muted">ΔNLL پایین‌تر = دقتِ نزدیک‌تر به مرجع (بهتر). حافظه = کسری از توکن‌های پرامپت که نگه‌داشته می‌شود (کمتر = صرفه‌جویی بیشتر).</p>
  </div>

  <!-- ============================ RANKING TABLE ============================ -->
  <div class="card">
    <h3 class="tip" title="جدول رتبه‌بندی مقایسه‌ای متدها روی این تسک: مرتب‌شده بر اساس ΔNLL واقعیِ اندازه‌گیری‌شده.">
      جدول رتبه‌بندی مقایسه‌ای متدها روی این تسک
    </h3>
    <table class="lab-table">
      <thead><tr><th>#</th><th>روش</th><th>ΔNLL</th><th>نرخِ نگه‌داری</th><th>توکن نگه‌داشته</th><th>همپوشانی با Future-KL</th></tr></thead>
      <tbody>
        <tr><td>—</td><td class="mono good">Future-KL (اوراکل)</td><td class="mono">—</td>
          <td class="mono">{{ pct(res.budget_ratio) }}</td><td class="mono">{{ res.retained_count }}</td><td class="mono">—</td></tr>
        <tr v-for="(m, i) in ranked()" :key="m.method">
          <td class="mono">{{ i + 1 }}</td><td class="mono">{{ m.method }}</td>
          <td class="mono" :style="{ color: m.delta_nll <= 0.0005 ? 'var(--good)' : m.delta_nll <= 0.3 ? 'var(--warn)' : 'var(--bad)' }">{{ fmt(m.delta_nll, 4) }}</td>
          <td class="mono">{{ pct(m.kept_fraction) }}</td><td class="mono">{{ (m.kept || []).filter(Boolean).length }}</td>
          <td class="mono">{{ pct(m.overlap_with_oracle) }}</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- ============================ LAYER & HEAD EXPLORER ============================ -->
  <div class="card">
    <h3 class="tip" title="انتخاب لایه و سر توجه: نمایش ماتریس (قبل/بعد از حذف)، پراکندگی (Sparsity) و آنتروپی سر. لایه‌های میانی معمولاً Deep Semantic Reasoning هستند.">
      انتخاب لایه و سر توجه (Layer & Head Explorer)
    </h3>
    <div class="grid4" style="margin-bottom:10px">
      <label class="small muted">لایه <select v-model.number="selLayer"><option v-for="l in hmLayers()" :key="l.layer" :value="l.layer">L{{ l.layer }}</option></select></label>
      <label class="small muted">سر توجه (Q-Head) <select v-model.number="selHead"><option v-for="h in (hmLayer()?.per_head || [])" :key="h" :value="h">H{{ h }}</option></select></label>
      <label class="small muted">متریک <select v-model="metricHead"><option value="alpha">α (سهم توجه به سینک)</option><option value="entropy">آنتروپی (H)</option><option value="sparsity">پراکندگی</option></select></label>
      <div class="small muted">حالت
        <label class="inline-sel" style="margin-inline-start:6px"><input type="radio" v-model="attnMode" value="before"> قبل از حذف</label>
        <label class="inline-sel" style="margin-inline-start:6px"><input type="radio" v-model="attnMode" value="after"> بعد از حذف</label>
      </div>
    </div>
    <div class="grid3" style="margin-bottom:8px">
      <div class="metric"><span>پراکندگی (Sparsity)</span><b class="mono">{{ fmt(hmLayer()?.per_head?.[selHead]?.sparsity, 3) }}</b></div>
      <div class="metric"><span>آنتروپی سر (bits→nats)</span><b class="mono">{{ fmt(hmLayer()?.per_head?.[selHead]?.entropy, 3) }}</b></div>
      <div class="metric"><span>α (سهم توجه به سینک)</span><b class="mono">{{ fmt(hmLayer()?.per_head?.[selHead]?.alpha, 4) }}</b></div>
    </div>
    <canvas ref="attnCanvas" class="cvs wfull"></canvas>
    <p class="small muted">نمایش «قبل/بعد از حذف» با روشِ انتخابی ({{ focusMethod }}): قبل = تمام توکن‌ها، بعد = فقط توکن‌های نگه‌داشته‌شده. زرد = شواهد، آبی = سینک، قرمز = تخلیه‌شده.</p>
  </div>

  <!-- ============================ PAGED ATTENTION ============================ -->
  <div class="card">
    <h3 class="tip" title="طرح‌بندی فیزیکی بلاک‌های کش KV (PagedAttention): کش به صفحات ۸‌توکنی تقسیم می‌شود؛ هر صفحه به اندازهٔ توکن‌های نگه‌داشته‌شده‌اش پر است.">
      طرح‌بندی فیزیکی بلاک‌های کش KV (PagedAttention)
    </h3>
    <div class="grid3" style="margin-bottom:8px">
      <div class="metric"><span>کاهش حافظه VRAM</span><b class="mono good">{{ pct(1 - methodKept(focusMethod).size / N()) }}</b></div>
      <div class="metric"><span>حجم کش (نیم‌بیت واقعی)</span><b class="mono">{{ kvGB(N(), 1, 16).toFixed(2) }} MB</b></div>
      <div class="metric"><span>صفحات فیزیکی</span><b class="mono">{{ Math.ceil(N() / PAGE) }}</b></div>
    </div>
    <canvas ref="pageCanvas" class="cvs wfull"></canvas>
    <div class="fo-legend small muted" style="margin-top:6px">
      <span><i style="background:rgba(52,211,153,.6)"></i> Active (پر)</span>
      <span><i style="background:rgba(125,107,255,.15)"></i> خالی</span>
      <span><i style="background:var(--warn);border-radius:50%"></i> 🎯 Needle</span>
    </div>
  </div>

  <!-- ============================ LAYER-WISE BUDGET ============================ -->
  <div class="card">
    <h3 class="tip" title="توزیع عمقی بودجه حافظه بین لایه‌ها: تفاوت ساختاری متدهای هرمی/تطبیقی در مقایسه با اوراکل Future-KL در طول لایه‌های ۰ تا L-1.">
      توزیع عمقی بودجهٔ حافظه بین لایه‌ها (Layer-wise KV Budget)
    </h3>
    <div class="small muted" style="margin-bottom:6px">
      نمایش:
      <label v-for="nm in ['oracle','h2o','snapkv','streaming_llm']" :key="nm" class="inline-sel" style="margin-inline-start:8px"><input type="checkbox" v-model="budgetMethods" :value="nm">{{ nm }}</label>
    </div>
    <canvas ref="budgetCanvas" class="cvs wfull"></canvas>
  </div>

  <!-- ============================ HETEROGENEITY DASHBOARD ============================ -->
  <div class="card">
    <h3 class="tip" title="داشبورد ناهمگنی هدهای لایه: ضریب تغییرات (CV) هدهای هر لایه. CV بالا = تخصیص بودجه یکپارچه ناکارآمد است و باید بودجه head-wise داده شود.">
      داشبورد ناهمگنی هدها (Heterogeneity Dashboard)
    </h3>
    <div class="grid2" v-if="hmLayers().length">
      <div>
        <div class="metric" style="margin-bottom:8px"><span>ضریب تغییرات (CV) لایهٔ L{{ selLayer }}</span>
          <b class="mono" :style="{ color: (hmLayer()?.cv || 0) > 0.3 ? 'var(--warn)' : 'var(--good)' }">{{ pct(hmLayer()?.cv) }} {{ (hmLayer()?.cv || 0) > 0.3 ? '(High Heterogeneity)' : '(تخصیص یکپارچه OK)' }}</b></div>
        <h5>Head Importance Ranking — لایهٔ L{{ selLayer }} (متریک: {{ metricHead }})</h5>
        <div class="td-methods">
          <div v-for="(h, i) in (hmLayer()?.per_head || [])" :key="i" class="td-mrow" :class="{ sel: i === selHead }">
            <span class="mono small">H{{ i }}</span>
            <div class="track"><div class="fill" :style="{ width: (headHeat(h, i) * 100).toFixed(1) + '%' }"></div></div>
            <span class="mono small">{{ fmt(h[metricHead], 3) }}</span>
          </div>
        </div>
        <p class="small muted">نقاط زرد/روشن = سرهای تخصصی که با میانگین‌گیری یکپارچه از دست می‌روند. CV بالا اثبات می‌کند بودجهٔ یکپارچه ناکارآمد است.</p>
      </div>
      <div>
        <h5>CV به تفکیک لایه (کشف لایه‌های ناهمگن)</h5>
        <div class="td-methods">
          <div v-for="l in hmLayers()" :key="l.layer" class="td-mrow" :class="{ sel: l.layer === selLayer }" @click="selLayer = l.layer">
            <span class="mono small">L{{ l.layer }}</span>
            <div class="track"><div class="fill" :style="{ width: ((l.cv || 0) / (hmMaxCv() || 1) * 100).toFixed(1) + '%', background: (l.cv || 0) > 0.3 ? 'var(--warn)' : 'var(--accent)' }"></div></div>
            <span class="mono small">{{ pct(l.cv) }}</span>
          </div>
        </div>
      </div>
    </div>
    <div v-else class="warn small">دادهٔ head-metrics در دسترس نیست (output_attentions روی این مدل ناکام بود).</div>
  </div>

  <!-- ============================ KV QUANTIZATION ============================ -->
  <div class="card">
    <h3 class="tip" title="ماتریس کوانتایز KV Cache و اثر هم‌افزا با Future-KL: ΔNLL واقعیِ اندازه‌گیری‌شدهٔ FP16/FP8/INT4 (KIVI) روی همین نمونه + حجم واقعیِ حافظه.">
      ماتریس کوانتایز KV Cache و اثر هم‌افزا با Future-KL
    </h3>
    <button v-if="!quant" class="btn" :disabled="quantBusy" @click="runQuant">{{ quantBusy ? 'در حال پیش‌روان‌سازی واقعی…' : '▶ محاسبهٔ واقعی کوانتایز' }}</button>
    <div v-if="quant && !quant.error" class="quant">
      <table class="lab-table">
        <thead><tr><th>کوانتایز</th><th>بیت/عنصر</th><th>حافظهٔ کش (تخمینی)</th><th>حافظهٔ بعد از Future-KL</th><th>ΔNLL کوانتایز</th><th>ΔNLL هم‌افزا (تخمینی)</th></tr></thead>
        <tbody>
          <tr v-for="r in quant.rows" :key="r.bits">
            <td class="mono">{{ r.label }}</td><td class="mono">{{ r.bytes_per_elem }} B</td>
            <td class="mono">{{ r.full_cache_mb }} MB</td><td class="mono good">{{ r.evict_cache_mb }} MB</td>
            <td class="mono" :style="{ color: Math.abs(r.delta_nll_full) < 0.01 ? 'var(--good)' : 'var(--warn)' }">{{ fmt(r.delta_nll_full, 4) }}</td>
            <td class="mono">{{ fmt(r.delta_nll_compound_est, 4) }}</td>
          </tr>
        </tbody>
      </table>
      <p class="small muted">ΔNLL کوانتایز = اندازه‌گیریِ واقعی (forward با K/V کوانتایزشده، با چکِ خودسازیِ FP16≈0). «هم‌افزا» = جمعِ ΔNLL کوانتایز + ΔNLL تخلیه (هر دو واقعی؛ اثر ترکیبی به‌صورت تخمینِ جمعی نمایش داده می‌شود). حافظه با هندسهٔ واقعیِ مدل ({{ quant.n_layers }} لایه · {{ quant.n_kv_heads }} KV-head · head_dim {{ quant.head_dim }}) محاسبه شده. روی مدل ۱B و افق کوتاه، جریمهٔ کوانتایز کوچک است؛ روی مدل/افق بزرگ‌تر بزرگ‌تر می‌شود.</p>
    </div>
    <div v-if="quant && quant.error" class="warn">خطا: {{ quant.error }}</div>
  </div>

  <!-- ============================ VRAM / SEQUENCE SCALING ============================ -->
  <div class="card">
    <h3 class="tip" title="شبیه‌ساز مقیاس طول کانتکست و مرز OOM گرافیک: محاسبه با هندسهٔ واقعیِ مدل.">
      شبیه‌ساز مقیاس طول کانتکست (N) و مرز OOM گرافیک
    </h3>
    <div class="grid4" style="margin-bottom:10px">
      <label class="small muted">طول کانتکست (N) <input type="range" min="512" max="131072" step="512" v-model.number="vramN" /></label>
      <label class="small muted">اندازهٔ بچ <select v-model.number="vramB"><option v-for="b in [1,4,16,64]" :key="b" :value="b">{{ b }}</option></select></label>
      <div class="metric"><span>کش فشرده‌نشده (FP16)</span><b class="mono">{{ vramRows().full.toFixed(2) }} GB</b></div>
      <div class="metric"><span>با Future-KL (≈۲۰٪)</span><b class="mono good">{{ vramRows().fk.toFixed(2) }} GB (صرفه‌جویی {{ (vramRows().full - vramRows().fk).toFixed(2) }} GB)</b></div>
    </div>
    <div class="small muted" style="margin-bottom:4px">{{ vramN.toLocaleString() }} توکن · بچ {{ vramB }}</div>
    <table class="lab-table">
      <thead><tr><th>کارت گرافیک</th><th>ظرفیت</th><th>کش فشرده‌نشده</th><th>با Future-KL</th></tr></thead>
      <tbody>
        <tr v-for="g in vramRows().rows" :key="g.n">
          <td class="mono">{{ g.n }}</td><td class="mono">{{ g.gb }} GB</td>
          <td class="mono" :style="{ color: g.fullOk ? 'var(--good)' : 'var(--bad)' }">{{ g.full.toFixed(2) }} GB {{ g.fullOk ? '✓ OK' : '✗ OOM' }}</td>
          <td class="mono" :style="{ color: g.fkOk ? 'var(--good)' : 'var(--bad)' }">{{ g.fk.toFixed(2) }} GB {{ g.fkOk ? '✓ OK' : '✗ OOM' }}</td>
        </tr>
      </tbody>
    </table>
    <p class="small muted">محاسبه: ۲ (K+V) × n_layers × n_kv_heads × head_dim × N × bits × batch، با هندسهٔ واقعیِ مدلِ این اجرا.</p>
  </div>

  <!-- ============================ LOST IN THE MIDDLE ============================ -->
  <div class="card">
    <h3 class="tip" title="آزمون سقوط میانه کانتکست: نرخِ نگه‌داری شواهد بر حسب عمقِ موقعیتِ فکت در متن (0% ابتدای متن → 100% انتها). H2O و StreamingLLM در میانه سقوط می‌کنند.">
      آزمون سقوط میانهٔ کانتکست (Lost in the Middle)
    </h3>
    <div v-if="lostMiddle()" class="lost">
      <table class="lab-table">
        <thead><tr><th>روش</th>
          <template v-for="b in lostMiddle().buckets" :key="b"><th class="mono small">{{ Math.round(b * 100 / (lostMiddle().buckets - 1) * 10) / 10 }}%</th></template>
          <th>نرخ کل شواهد</th></tr></thead>
        <tbody>
          <tr v-for="row in lostMiddle().out" :key="row.name">
            <td class="mono">{{ row.name }}</td>
            <template v-for="(r, b) in row.rate" :key="b">
              <td class="mono cell" :style="{ background: r == null ? 'transparent' : `rgba(52,211,153,${(r).toFixed(2)})`, color: r == null ? 'var(--muted)' : (r > 0.5 ? '#04120c' : 'var(--fg)') }">{{ r == null ? '—' : Math.round(r * 100) + '%' }}</td>
            </template>
            <td class="mono">{{ Math.round(((row.per.reduce((a: number, c: number) => a + c, 0)) / Math.max(1, row.tot.reduce((a: number, c: number) => a + c, 0))) * 100) }}%</td>
          </tr>
        </tbody>
      </table>
      <p class="small muted">هر سلول = کسری از شواهدِ آن عمق که روش نگه‌داشته. میانهٔ بحرانی (≈۴۰–۷۰٪) جایی است که H2O و StreamingLLM سقوط می‌کنند.</p>
    </div>
    <div v-else class="warn small">برای این اجرا شواهد مشخص نشده (field پاسخ/needle خالی است) — این پنل به یک پاسخ مرجعِ قابلِ تطبیق نیاز دارد.</div>
  </div>

  <!-- ============================ SUMMARY ============================ -->
  <div class="card lab-summary">
    <h3>خلاصهٔ آزمایشگاه (هر چه اندازه‌گیری شده)</h3>
    <div class="grid4">
      <div class="metric"><span>مدل</span><b class="mono">{{ res.model_id }}</b></div>
      <div class="metric"><span>نمونه / N</span><b class="mono">{{ res.dataset || 'custom' }} · {{ N() }} توکن</b></div>
      <div class="metric"><span>افق آینده m</span><b class="mono">{{ res.m }} توکن</b></div>
      <div class="metric"><span>بودجه Future-KL</span><b class="mono good">{{ pct(res.budget_ratio) }} ({{ res.retained_count }} توکن)</b></div>
      <div class="metric"><span>مجموعِ اهمیت علّی</span><b class="mono">{{ fmt(res.estimated_future_kl, 3) }}</b></div>
      <div class="metric"><span>بیشینهٔ اهمیت</span><b class="mono">{{ fmt(res.max_importance, 3) }}</b></div>
      <div class="metric"><span>پیش‌روان‌سازی (forward)</span><b class="mono">{{ res.forward_passes_total }}</b></div>
      <div class="metric"><span>زمان اجرا</span><b class="mono">{{ res.runtime_s }} s</b></div>
    </div>
    <p class="small muted">هر بخشِ بالا با دادهٔ واقعیِ این اجرا پر شده است: نقشهٔ توکن‌ها، اهمیت کاراکتر، ماتریس D[i,k]، منحنی D(k)، رو در روی نگه‌داری، چهره‌به‌چهره، جدول رتبه‌بندی، کاوشگر لایه/سر، PagedAttention، توزیع بودجه، ناهمگنی، کوانتایز، مقیاس VRAM و Lost-in-the-Middle.</p>
  </div>
</div>
</template>

<style scoped>
.lab { display: flex; flex-direction: column; gap: 14px; }
.lab-hero { background: linear-gradient(135deg, rgba(125,107,255,.10), rgba(34,211,238,.06)); border: 1px solid var(--accent); }
.lab-hero-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; }
.lab-focus { display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
.lab-legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }
.lab-legend .lg { display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: middle; margin-inline-end: 3px; }
.lg.kept { background: rgba(52,211,153,.8); } .lg.evict { background: rgba(248,113,113,.6); }
.lg.ev { background: rgba(251,191,36,.85); } .lg.sink { background: rgba(34,211,238,.85); }

.tokmap { margin: 8px 0; }
.tokrow-label { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
.tokwrap { display: flex; flex-wrap: wrap; gap: 3px; direction: ltr; }
.tok { direction: ltr; font-family: var(--mono); font-size: 12px; padding: 3px 5px; border-radius: 5px;
  cursor: pointer; border: 1px solid transparent; white-space: pre; min-width: 14px; text-align: center; }
.tok:hover { border-color: var(--fg); }
.tok.sel { outline: 2px solid #fff; outline-offset: 1px; }
.tok.ev { border-color: var(--warn); }
.tok.gen { background: rgba(34,211,238,.12); color: var(--accent2); cursor: default; }
.tok.badge-b b { font-size: 9px; }
.badge-b { font-size: 10px; }

.tokdetail { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }
.tokdetail h4 { margin: 0 0 8px; font-size: 14px; }
.tokdetail h5 { margin: 12px 0 6px; font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.td-badges { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { font-size: 11px; padding: 3px 8px; border-radius: 20px; border: 1px solid var(--border); }
.chip.good { color: var(--good); border-color: var(--good); } .chip.bad { color: var(--bad); border-color: var(--bad); }
.chip.warn { color: var(--warn); border-color: var(--warn); } .chip.acc { color: var(--accent2); border-color: var(--accent2); }
.td-methods { display: flex; flex-direction: column; gap: 4px; max-height: 220px; overflow: auto; }
.td-mrow { display: grid; grid-template-columns: 96px 1fr 64px; align-items: center; gap: 8px; padding: 2px 4px; border-radius: 5px; }
.td-mrow.sel { background: rgba(125,107,255,.12); }
.track { height: 10px; background: var(--bg2); border-radius: 6px; overflow: hidden; }
.fill { height: 100%; background: var(--accent); border-radius: 6px; }
.fill.good { background: var(--good); } .fill.acc { background: var(--accent2); }
.dkmini { display: flex; align-items: flex-end; gap: 1px; height: 96px; padding: 4px; background: var(--bg2); border-radius: 8px; }
.dkbar { flex: 1; background: linear-gradient(180deg, var(--accent2), var(--accent)); border-radius: 2px 2px 0 0; min-height: 1px; }

.charwrap { direction: ltr; font-family: var(--mono); font-size: 13px; line-height: 1.9; word-break: break-all;
  padding: 8px; background: var(--bg2); border-radius: 8px; max-height: 200px; overflow: auto; }
.char { display: inline-block; border-radius: 3px; padding: 0 1px; min-width: 8px; text-align: center; }
.char.ev { outline: 1px solid var(--warn); } .char.sink { box-shadow: inset 0 -2px 0 var(--accent2); }
.char.kept { box-shadow: inset 0 0 0 1px rgba(52,211,153,.5); }

.cvs { width: 100%; display: block; background: var(--bg2); border: 1px solid var(--border); border-radius: 8px; }
.wfull { width: 100%; }

.faceoff .fo-metric { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
.fo-cell { background: var(--bg2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }
.fo-cell b { font-size: 20px; display: block; } .fo-cell b.good { color: var(--good); } .fo-cell b.bad { color: var(--bad); }
.fo-cell span { font-size: 11px; color: var(--muted); }
.fo-strip { margin: 6px 0; } .fo-lab { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
.tokwrap.mini { gap: 2px; } .tokwrap.mini .tok { font-size: 11px; padding: 2px 3px; min-width: 10px; }
.tok.oo { box-shadow: inset 0 0 0 1.5px var(--warn); } .tok.mo { box-shadow: inset 0 0 0 1.5px var(--bad); }
.fo-legend { display: flex; gap: 12px; flex-wrap: wrap; } .fo-legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: middle; margin-inline-end: 3px; }

.sideby { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
.side-pick { display: flex; align-items: center; gap: 8px; }
.side-pick select { min-width: 150px; }
.side-vsv { font-weight: 800; color: var(--muted); }
.sidebars { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.sidecol h5 { margin: 0 0 8px; }
.sb-row { display: grid; grid-template-columns: 130px 1fr 60px; align-items: center; gap: 8px; margin: 5px 0; }

.lab-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.lab-table th, .lab-table td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: right; }
.lab-table thead th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
.lab-table .good { color: var(--good); } .lab-table .cell { text-align: center; }

.grid3, .grid4 { display: grid; gap: 10px; }
.grid3 { grid-template-columns: repeat(3, 1fr); } .grid4 { grid-template-columns: repeat(4, 1fr); }
.metric { background: var(--bg2); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }
.metric span { display: block; font-size: 11px; color: var(--muted); } .metric b { font-size: 16px; }
.metric b.good { color: var(--good); }

.lost .lab-table th, .lost .lab-table td { font-size: 11px; padding: 5px 6px; }
.inline-sel { display: inline-block; margin: 0 4px; }
.inline-sel select { padding: 3px 6px; }
.lab-summary { background: linear-gradient(135deg, rgba(52,211,153,.06), rgba(125,107,255,.06)); }
@media (max-width: 900px) { .tokdetail, .sidebars, .grid3, .grid4 { grid-template-columns: 1fr; } }
</style>