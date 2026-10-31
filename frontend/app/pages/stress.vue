<script setup lang="ts">
import { QUANTIZATION_PROFILES, GPU_HARDWARE_TARGETS, calculateVramBreakdown, generateLatexTable, generateBibtex } from '~/data/quant'
import { KV_METHODS_REGISTRY } from '~/data/benchmarkSuite'

const { get } = useApi()
const { run } = useJob()
const models = ref<{ id: string }[]>([])

// --- ماشین‌حساب VRAM / کوانتیزیشن (پورت‌شده از myTest exportAndStressUtils) ---
const quantId = ref('fp16')
const gpuName = ref('NVIDIA RTX 4090')
const ctxLen = ref(8192)
const batchSize = ref(1)
const retention = ref(20) // ٪ نگهداشت کش
const archInfo = ref<any>(null)
const copied = ref('')

const quant = computed(() => QUANTIZATION_PROFILES.find((q) => q.id === quantId.value)!)
const gpu = computed(() => GPU_HARDWARE_TARGETS.find((g) => g.name === gpuName.value)!)
const vramModel = computed(() => {
  const a = archInfo.value
  if (!a?.num_layers) return null
  return {
    id: form.model_id, name: form.model_id, family: 'custom', paramSize: `${a.params_est_b ?? '?'}B`,
    contextLength: a.context_length || 8192, attentionType: (a.attention_type || 'MHA') as any,
    numLayers: a.num_layers, numAttentionHeads: a.num_attention_heads || 32,
    numKvHeads: a.num_kv_heads || a.num_attention_heads || 32, vocabSize: a.vocab_size || 0,
    persianFertility: 0, englishFertility: 0, positionalEncoding: 'RoPE' as any,
    isLightweight: false, isDefault: false, hfUrl: `https://huggingface.co/${form.model_id}`,
    descriptionFa: '', descriptionEn: '',
  }
})
const vram = computed(() => (vramModel.value ? calculateVramBreakdown(vramModel.value, ctxLen.value, batchSize.value, quant.value.bytesPerElement, retention.value / 100) : null))
const fits = computed(() => (vram.value ? vram.value.totalVramGb <= gpu.value.vramGb : null))

async function loadArch() {
  try { archInfo.value = await get(`/api/models/${encodeURIComponent(form.model_id)}/architecture`) } catch { archInfo.value = null }
}
async function copyText(kind: string, t: string) {
  try { await navigator.clipboard.writeText(t); copied.value = kind; setTimeout(() => (copied.value = ''), 1500) } catch {}
}
function download(t: string, name: string, mime: string) {
  const b = new Blob([t], { type: mime }); const a = document.createElement('a')
  a.href = URL.createObjectURL(b); a.download = name; a.click(); URL.revokeObjectURL(a.href)
}
function exportCsv() {
  const rows = ['budget,nll_ref,oracle,h2o,position,streaming,random']
  for (const r of res.value?.per_budget || []) {
    rows.push([Math.round(r.budget * 100) + '%', r.nll_ref, r.oracle, r.h2o, r.position, r.streaming, r.random].map((v) => (v == null ? '' : Number(v).toFixed(6))).join(','))
  }
  download(rows.join('\n'), `stress_${form.model_id.replace(/\W+/g, '_')}.csv`, 'text/csv;charset=utf-8')
}
function latexFromStress() {
  if (!vramModel.value) return ''
  return generateLatexTable(KV_METHODS_REGISTRY, vramModel.value, form.m, Math.round(retention.value))
}

onMounted(async () => {
  try { models.value = (await get('/api/models')).models } catch {}
  await loadArch()
})

const form = reactive({
  model_id: 'google/gemma-3-1b-pt',
  dataset: 'allenai/openbookqa',
  row_idx: 275 as number | null,
  custom_prompt: '',
  m: 100,
})
const busy = ref(false); const err = ref(''); const res = ref<any>(null)

async function runStress() {
  busy.value = true; err.value = ''
  try { res.value = (await run<any>('/api/stress/run', { ...form })).result }
  catch (e: any) { err.value = e.message || String(e) } finally { busy.value = false }
}
watch(() => form.model_id, loadArch)
function maxDNLL() {
  const v = res.value?.per_budget || []
  let mx = 1e-9
  for (const r of v) for (const k of ['oracle', 'h2o', 'position', 'streaming', 'random']) mx = Math.max(mx, Math.abs(r[k] ?? 0))
  return mx
}
function maxArr(a: number[]) { return Math.max(1e-9, ...a.map((x) => Math.abs(x))) }
</script>

<template>
  <h1 class="tip" title="آزمون مقاومت (Stress Test): ارزیابیِ افتِ کاراییِ سیاست‌های نگهداشت KV هنگام کاهشِ چشمگیرِ بودجهٔ KV (۵٪ تا ۶۰٪) و رسمِ منحنیِ حساسیت گام‌به‌گام.">تب ۵ دمو — آزمون مقاومت (Stress): بودجه و افق</h1>
  <p class="muted">برای یک نمونه: ذخیرهٔ ΔNLL واقعی هر سیاست را در ۸ بودجه (۵٪..۶۰٪) و منحنی per-step را در بودجه‌های افراطی می‌سنجیم.</p>

  <div class="card">
    <div class="grid4">
      <label>مدل <select v-model="form.model_id"><option v-for="m in models" :key="m.id" :value="m.id">{{ m.id }}</option></select></label>
      <label>دیتاست <input v-model="form.dataset" /></label>
      <label>ردیف <input type="number" v-model.number="form.row_idx" /></label>
      <label>متن دستی <input v-model="form.custom_prompt" placeholder="(جایگزین دیتاست)" /></label>
    </div>
    <button class="btn" :disabled="busy" @click="runStress">{{ busy ? 'در حال آزمون مقاومت…' : '▶ اجرای آزمون مقاومت' }}</button>
    <span v-if="res" class="muted small">N={{ res.N }} · m={{ res.m }} · {{ res.device }}</span>
  </div>
  <div v-if="err" class="card warn">{{ err }}</div>

  <template v-if="res?.per_budget?.length">
    <div class="card">
      <h3>ΔNLL واقعی در برابر بودجه (پایین‌تر = بهتر؛ هر نقطه یک re-compute است)</h3>
      <div class="grid2">
        <div>
          <div v-for="pol in ['oracle','h2o','position','streaming','random']" :key="pol" style="margin:10px 0">
            <div class="polrow"><span class="mono" style="width:80px">{{ pol }}</span>
              <span class="muted small">ΔNLL: {{ res.per_budget.map((r: any) => (r[pol] ?? 0) - r.nll_ref).map((v: number) => v.toFixed(3)).join(' → ') }}</span></div>
            <div class="polrow">
              <div class="track"><div v-for="r in res.per_budget" :key="r.budget" class="fill"
                   :style="{ width: (100 / res.per_budget.length - 2) + '%', height: '12px', display: 'inline-block', marginRight: '2px',
                             opacity: 0.35 + 0.65 * ((Math.abs((r[pol] ?? 0) - r.nll_ref)) / maxDNLL()) ,
                             background: pol === 'oracle' ? 'var(--good)' : pol === 'h2o' ? 'var(--warn)' : 'var(--accent)' }" /></div>
            </div>
          </div>
          <p class="small muted">بازهٔ بودجه‌ها: {{ res.budgets.join(' % , ') }} % — خط مبنا (full Context) = <span class="mono">{{ res.per_budget[0].nll_ref?.toFixed(4) }}</span></p>
        </div>
        <div>
          <h3 style="font-size:13px">منحنی per-step (NLL معیار مرجع بهینه در بودجه‌های افراطی)</h3>
          <div v-for="(arr, name) in res.per_step_nll_extremes" :key="name" class="card2-block">
            <p class="small mono">{{ name }}</p>
            <div class="bars" style="height:70px; align-items:flex-end">
              <div v-for="(v, i) in arr" :key="i" class="bar" :style="{ height: (8 + (Math.abs(v) / maxArr(arr)) * 58) + 'px' }" :title="`step ${i}: ${v.toFixed(3)}`" />
            </div>
          </div>
        </div>
      </div>
    </div>
    <div class="card">
      <h3>جدول ارقام</h3>
      <div class="flexwrap" style="margin-bottom:8px">
        <button class="btn btn-sm" @click="exportCsv">⬇ خروجی CSV</button>
        <button class="btn btn-sm" :disabled="!vramModel" @click="copyText('tex', latexFromStress())">{{ copied === 'tex' ? '✓' : 'کپی جدول LaTeX (ادبیات)' }}</button>
        <button class="btn btn-sm" @click="copyText('bib', generateBibtex())">{{ copied === 'bib' ? '✓' : 'کپی BibTeX' }}</button>
      </div>
      <table class="tt">
        <tr><th>بودجه</th><th>nll_ref</th><th>oracle</th><th>h2o</th><th>position</th><th>streaming</th><th>random</th></tr>
        <tr v-for="r in res.per_budget" :key="r.budget">
          <td class="mono">{{ Math.round(r.budget * 100) }}%</td><td class="mono">{{ r.nll_ref?.toFixed(4) }}</td>
          <td class="mono">{{ r.oracle?.toFixed(4) }}</td><td class="mono">{{ r.h2o?.toFixed(4) }}</td>
          <td class="mono">{{ r.position?.toFixed(4) }}</td><td class="mono">{{ r.streaming?.toFixed(4) }}</td>
          <td class="mono">{{ r.random?.toFixed(4) }}</td>
        </tr>
      </table>
    </div>
  </template>

  <!-- ماشین‌حساب VRAM و پروفایل کوانتیزیشن (پورت myTest) -->
  <div class="card" style="margin-top:16px">
    <h3>ماشین‌حساب VRAM: کوانتیزیشن × بودجهٔ کش <span class="small muted">(تحلیل سمت کلاینت، معماری از config واقعی)</span></h3>
    <div class="grid4" style="margin:10px 0">
      <label>پروفایل دقت
        <select v-model="quantId">
          <option v-for="q in QUANTIZATION_PROFILES" :key="q.id" :value="q.id">{{ q.name }} ({{ q.bitsPerElement }}bit)</option>
        </select>
      </label>
      <label>سخت‌افزار هدف
        <select v-model="gpuName">
          <option v-for="g in GPU_HARDWARE_TARGETS" :key="g.name" :value="g.name">{{ g.name }} — {{ g.vramGb }}GB</option>
        </select>
      </label>
      <label>طول زمینه <input v-model.number="ctxLen" type="number" min="128" step="128"></label>
      <label>Batch / نگهداشت٪
        <div class="row"><input v-model.number="batchSize" type="number" min="1" style="width:70px">
        <input v-model.number="retention" type="number" min="5" max="100" step="5" style="width:80px"></div>
      </label>
    </div>
    <p class="small muted">{{ quant.descriptionFa }} <span class="ltr">({{ quant.hardwareSupport }})</span></p>

    <template v-if="vram">
      <div class="grid cols-4" style="margin:10px 0">
        <div class="card metric"><span class="k">وزن مدل</span><span class="v mono">{{ vram.modelWeightsGb.toFixed(2) }} GB</span></div>
        <div class="card metric"><span class="k">کش فشرده‌شده</span><span class="v mono">{{ vram.effectiveKvGb.toFixed(2) }} <span class="small muted">/ {{ vram.uncompressedKvGb.toFixed(2) }}</span></span></div>
        <div class="card metric"><span class="k">اکتیواسیون+CUDA</span><span class="v mono">{{ vram.activationsGb.toFixed(2) }} GB</span></div>
        <div class="card metric"><span class="k">مجموع</span><span class="v mono" :style="{ color: fits ? 'var(--good)' : 'var(--bad)' }">{{ vram.totalVramGb.toFixed(2) }} GB</span></div>
      </div>
      <div class="bar-outer track" style="height:16px;position:relative;background:rgba(0,0,0,.3);border:1px solid var(--border);border-radius:8px">
        <div :style="{ position: 'absolute', insetBlock: 0, insetInlineStart: 0, width: Math.min(100, (vram.modelWeightsGb / gpu.vramGb) * 100) + '%', background: 'var(--accent)', opacity: .85 }" />
        <div :style="{ position: 'absolute', insetBlock: 0, insetInlineStart: Math.min(100, (vram.modelWeightsGb / gpu.vramGb) * 100) + '%', width: Math.min(100 - Math.min(100, (vram.modelWeightsGb / gpu.vramGb) * 100), (vram.effectiveKvGb / gpu.vramGb) * 100) + '%', background: 'var(--accent2)', opacity: .85 }" />
        <div :style="{ position: 'absolute', insetBlock: 0, insetInlineStart: Math.min(100, ((vram.modelWeightsGb + vram.effectiveKvGb) / gpu.vramGb) * 100) + '%', width: Math.min(100 - Math.min(100, ((vram.modelWeightsGb + vram.effectiveKvGb) / gpu.vramGb) * 100), (vram.activationsGb / gpu.vramGb) * 100) + '%', background: 'var(--warn)', opacity: .7 }" />
      </div>
      <p class="small" style="margin-top:8px" :style="{ color: fits ? 'var(--good)' : 'var(--bad)' }">
        {{ fits ? `✓ روی ${gpu.name} با ${gpu.vramGb}GB جا می‌شود (سرریز: ${Math.max(0, gpu.vramGb - vram.totalVramGb).toFixed(2)}GB آزاد).` : `✗ روی ${gpu.name} جا نمی‌شود — ${Math.max(0, vram.totalVramGb - gpu.vramGb).toFixed(2)}GB اضافه لازم است؛ بودجهٔ کش یا batch را کم کنید.` }}
        <span class="muted">وفاداری اتنشن این پروفایل: <span class="mono">{{ (quant.attnCosineFidelity * 100).toFixed(1) }}%</span> · جریمهٔ ΔNLL تقریبی: <span class="mono">+{{ quant.deltaNllPenalty.toFixed(3) }}</span></span>
      </p>
    </template>
    <p v-else class="small warn">معماری این مدل قابل خواندن نیست — ماشین‌حساب غیرفعال است.</p>
  </div>
</template>
