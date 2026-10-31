<script setup lang="ts">
/** کاتالوگ روش‌های تخلیهٔ کش KV — پورت‌شده از myTest (KV_METHODS_REGISTRY + snippet‌های کد) */
import { KV_METHODS_REGISTRY } from '~/data/benchmarkSuite'
import { METHOD_GITHUB_SNIPPETS } from '~/data/snippets'

const cat = ref<string>('all')
const openCode = ref<string>('')
const copied = ref('')

const cats = ['all', 'oracle', 'retained_kv', 'active_attention', 'baseline'] as const
const catLabel: Record<string, string> = {
  all: 'همه', oracle: 'اوراکل (کران بالا)', retained_kv: 'نگهداشت KV', active_attention: 'اتنشن فعال', baseline: 'خطوط پایه',
}
const shown = computed(() => KV_METHODS_REGISTRY.filter((m) => cat.value === 'all' || m.category === cat.value))

const statusLabel: Record<string, { t: string; c: string }> = {
  implemented: { t: 'پیاده‌سازی‌شده', c: 'var(--good)' },
  oracle_upper_bound: { t: 'کران بالای اوراکل', c: 'var(--accent)' },
  not_applicable: { t: 'خارج از دامنه', c: 'var(--muted, #888)' },
}

async function copyCode(id: string, code: string) {
  try { await navigator.clipboard.writeText(code); copied.value = id; setTimeout(() => (copied.value = ''), 1500) } catch {}
}
</script>

<template>
  <h1>کاتالوگ روش‌ها (KV-Cache Eviction Method Catalog)</h1>
  <p class="muted">
    ۱۶ روش از ادبیات پژوهشی (H2O، SnapKV، StreamingLLM، PyramidKV،…) با مکانیسم، نقاط قوت/ضعف، معیارهای گزارش‌شده در مقاله و
    قطعهٔ کد مرجع. اعداد این کارت‌ها <b>ادبیات</b> هستند — اعداد اندازه‌گیری‌شده در همین بستر را از
    <NuxtLink to="/benchmark">محکزنی روش‌ها</NuxtLink> بخواهید.
  </p>

  <div class="flexwrap" style="margin-bottom:14px">
    <button v-for="c in cats" :key="c" class="chip" :class="{ on: cat === c }" @click="cat = c">
      {{ catLabel[c] }} <span class="muted">({{ c === 'all' ? KV_METHODS_REGISTRY.length : KV_METHODS_REGISTRY.filter((m) => m.category === c).length }})</span>
    </button>
  </div>

  <div class="grid cols-2">
    <div v-for="m in shown" :key="m.id" class="card">
      <div class="row" style="justify-content:space-between">
        <b>{{ m.name }} <span class="muted small ltr">({{ m.id }})</span></b>
        <span class="pill" :style="{ color: statusLabel[m.status]?.c }">{{ statusLabel[m.status]?.t }}</span>
      </div>
      <div class="small muted ltr">{{ m.citation }} · {{ m.conference }} {{ m.year }}</div>

      <div class="grid cols-4" style="margin:10px 0;gap:6px">
        <div class="card metric" style="padding:6px"><span class="k small">Future-KL ↓</span><span class="v mono" style="font-size:14px">{{ m.futureKl.toFixed(2) }}</span></div>
        <div class="card metric" style="padding:6px"><span class="k small">ΔNLL ↓</span><span class="v mono" style="font-size:14px">{{ m.deltaNll.toFixed(2) }}</span></div>
        <div class="card metric" style="padding:6px"><span class="k small">Recall ↑</span><span class="v mono" style="font-size:14px">{{ (m.evidenceRecall * 100).toFixed(1) }}%</span></div>
        <div class="card metric" style="padding:6px"><span class="k small">بودجهٔ KV</span><span class="v mono" style="font-size:14px">{{ (m.kvAllocRatio * 100).toFixed(0) }}%</span></div>
      </div>

      <p class="small"><b>مکانیسم: </b>{{ m.mechanism }}</p>
      <p class="small" style="color:var(--good)"><b>+</b> {{ m.strengths }}</p>
      <p class="small" style="color:var(--bad)"><b>−</b> {{ m.weaknesses }}</p>

      <template v-if="METHOD_GITHUB_SNIPPETS[m.id]">
        <button class="btn btn-sm" style="margin-top:6px" @click="openCode = openCode === m.id ? '' : m.id">
          {{ openCode === m.id ? '▲ بستن کد مرجع' : '▼ کد مرجع (GitHub)' }}
        </button>
        <div v-show="openCode === m.id" style="margin-top:8px">
          <div class="small">
            <a class="linkbtn ltr" :href="METHOD_GITHUB_SNIPPETS[m.id].repo" target="_blank" rel="noopener">{{ METHOD_GITHUB_SNIPPETS[m.id].repo }}</a>
            <span class="muted ltr"> · {{ METHOD_GITHUB_SNIPPETS[m.id].paper }}</span>
          </div>
          <p class="small muted" style="margin:4px 0">{{ METHOD_GITHUB_SNIPPETS[m.id].explanationFa }}</p>
          <pre class="mono ltr codebox">{{ METHOD_GITHUB_SNIPPETS[m.id].pythonCode }}</pre>
          <button class="btn btn-sm" @click="copyCode(m.id, METHOD_GITHUB_SNIPPETS[m.id].pythonCode)">
            {{ copied === m.id ? '✓ کپی شد' : 'کپی کد' }}
          </button>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.codebox {
  background: rgba(0, 0, 0, 0.35); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px; font-size: 11px; line-height: 1.5; overflow-x: auto; max-height: 320px; margin: 6px 0;
}
.metric .k { display: block; }
</style>
