<script setup lang="ts">
// Per-token importance viewer for the kv_bench_v2 method zoo.
// For every prompt token it shows how EACH method rates that token's importance
// (the method's own scores, min-max normalized) and whether that method keeps
// the token. Focus a method to heat-map the grid; click a token to drill into
// all 22 methods' ratings for that one token.
const props = defineProps<{
  tokens: string[]
  methods: Array<{ method: string; delta_nll: number; kept_fraction: number;
    imp: number[]; kept: boolean[]; has_scores: boolean }>
  evidenceIdx?: number[]
  oracleKept?: number[]
  n?: number
}>()

const tokens = props.tokens
const methods = props.methods
const N = props.n ?? tokens.length
const evidence = new Set(props.evidenceIdx || [])
const oracleKept = new Set(props.oracleKept || [])

// Focus method = the best real (non full_kv) by dNLL, else the first.
function bestIdx(): number {
  const real = methods.map((m, i) => ({ m, i })).filter(({ m }) => m.method !== 'full_kv')
  if (!real.length) return 0
  real.sort((a, b) => a.m.delta_nll - b.m.delta_nll)
  return real[0].i
}
const focus = ref(bestIdx())
const selTok = ref<number | null>(null)

function heat(v: number): string {
  const a = Math.max(0, Math.min(1, v || 0))
  return `rgba(125,107,255,${(0.06 + a * 0.85).toFixed(3)})`
}
function tier(dnll: number): string {
  return dnll <= 0.0005 ? 'var(--good)' : dnll <= 0.3 ? 'var(--warn)' : 'var(--bad)'
}
function focusRow() { return methods[focus.value] }

// Detail panel: all methods' rating for the selected token, sorted desc.
function tokenDetail() {
  if (selTok.value == null) return []
  const t = selTok.value
  return methods
    .map((m) => ({ name: m.method, dnll: m.delta_nll, imp: m.imp?.[t] ?? 0,
      kept: m.kept?.[t] ?? false, has: m.has_scores }))
    .sort((a, b) => b.imp - a.imp)
}
const maxDetail = computed(() => Math.max(1e-9, ...tokenDetail().map((x) => x.imp)))

function pickMethod(i: number) { focus.value = i }
function pickTok(i: number) { selTok.value = selTok.value === i ? null : i }
</script>

<template>
  <div>
    <!-- method focus chips -->
    <div class="kvchips">
      <span
        v-for="(m, i) in methods" :key="m.method"
        class="kvchip" :class="{ on: i === focus }"
        :style="{ borderColor: i === focus ? 'var(--accent)' : 'var(--border)',
                 background: i === focus ? 'rgba(125,107,255,.12)' : 'var(--bg2)' }"
        @click="pickMethod(i)"
        :title="`${m.method} · ΔNLL ${m.delta_nll >= 0 ? '+' : ''}${m.delta_nll.toFixed(4)} · نگه‌داري ${Math.round((m.kept_fraction || 0) * 100)}%`">
        {{ m.method }}
        <span class="mono muted">{{ (m.delta_nll >= 0 ? '+' : '') + m.delta_nll.toFixed(3) }}</span>
      </span>
    </div>

    <!-- focused-method summary -->
    <p class="small" v-if="focusRow()">
      روشِ متمرکز: <b class="mono">{{ focusRow().method }}</b> · ΔNLL
      <span class="mono" :style="{ color: tier(focusRow().delta_nll) }">{{ (focusRow().delta_nll >= 0 ? '+' : '') + focusRow().delta_nll.toFixed(4) }}</span>
      · نگه‌داری <span class="mono">{{ Math.round((focusRow().kept_fraction || 0) * 100) }}%</span>
      <span class="muted">· رنگِ هر کاشی = اهمیتِ همان توکن از دیدِ این روش (پرترت = مهم‌تر)</span>
      <span v-if="!focusRow().has_scores" class="muted">· (این روش امتیاز تکتوکنی نمی‌دهد؛ جایگزین = رأی نگه‌داری)</span>
    </p>

    <!-- token heat grid (focused method) -->
    <div class="toktable kvgrid">
      <template v-for="(t, i) in tokens.slice(0, 220)" :key="i">
        <span
          class="tp kvcell"
          :class="{ sel: selTok === i, ev: evidence.has(i), ke: oracleKept.has(i), kept: focusRow()?.kept?.[i] }"
          :style="{ background: heat(focusRow()?.imp?.[i] ?? 0) }"
          :title="`توکن ${i} · «${t}»\n${focusRow()?.method}: اهمیت ${((focusRow()?.imp?.[i] ?? 0) * 100).toFixed(0)}% · ${focusRow()?.kept?.[i] ? 'نگه‌داشته' : 'حذف‌شده'}`"
          @click="pickTok(i)">
          <i>{{ i }}</i>{{ t }}<b>{{ ((focusRow()?.imp?.[i] ?? 0) * 100).toFixed(0) }}</b>
        </span>
      </template>
    </div>
    <p class="small muted">هر کاشی: شماره / رشته / اهمیت ۰–۱۰۰٪ از دیدِ روشِ متمرکز. کادرِ سبز = نگه‌داشته‌شده توسطِ همین روش؛ لبهٔ سبز روشن = توکنِ بازهٔ معیار؛ آبی = نگه‌داشته‌شده توسطِ معیار مرجع بهینه. روی کاشی بزنید تا همهٔ ۲۲ روش برای آن توکن باز شود.</p>

    <!-- per-token, all-methods detail -->
    <div v-if="selTok != null" class="kvdetail">
      <h3>امتیازِ همهٔ روش‌ها برای توکن <span class="mono">{{ selTok }}</span>
        <span class="muted small">«{{ tokens[selTok] }}»</span>
        <button class="linkbtn" @click="selTok = null">بستن</button>
      </h3>
      <div v-for="d in tokenDetail()" :key="d.name" class="kvdbar">
        <span class="mono" style="width:120px">{{ d.name }}</span>
        <div class="track"><div class="fill" :style="{ width: (d.imp / maxDetail * 100).toFixed(1) + '%',
          background: d.has ? 'var(--accent)' : 'var(--border)' }" /></div>
        <span class="mono" style="width:44px">{{ (d.imp * 100).toFixed(0) }}٪</span>
        <span class="mono small" style="width:84px" :style="{ color: tier(d.dnll) }">Δ{{ d.dnll >= 0 ? '+' : '' }}{{ d.dnll.toFixed(3) }}</span>
        <span class="small" :style="{ color: d.kept ? 'var(--good)' : 'var(--bad)', width:'90px' }">{{ d.kept ? '✓ نگه‌دارد' : '✗ حذف' }}</span>
      </div>
      <p class="small muted">هر ردیف یک روش است؛ نوار = اهمیتِ این توکن از دیدِ آن روش (نرمال‌شده ۰–۱۰۰٪). رنگِ Δ = کیفیتِ کلیِ روش. ستونِ پایانی: آیا این روش همین توکن را نگه می‌دارد؟</p>
    </div>
  </div>
</template>

<style scoped>
.kvchips { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 8px; }
.kvchip { font-family: var(--mono); font-size: 11px; padding: 3px 7px; border: 1px solid var(--border);
  border-radius: 6px; cursor: pointer; display: inline-flex; gap: 5px; align-items: center; }
.kvchip.on { font-weight: 700; }
.kvchip .muted { font-size: 10px; }
.kvgrid { max-height: 260px; }
.kvcell { cursor: pointer; }
.kvcell.kept { border-color: var(--good); box-shadow: 0 0 0 1px var(--good); }
.kvcell.sel { outline: 2px solid var(--accent2); outline-offset: 1px; }
.kvdetail { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }
.kvdbar { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
.kvdbar .track { flex: 1; }
</style>