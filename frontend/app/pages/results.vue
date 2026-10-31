<script setup lang="ts">
import { ref, computed } from 'vue'
const { json } = useApi()
const jobs = ref<any[]>([])
const detail = ref<any>(null)
const error = ref<string | null>(null)

async function load() {
  try { jobs.value = (await json('/api/jobs?limit=50')).jobs }
  catch (e: any) { error.value = String(e) }
}
onMounted(load)

async function open(j: any) {
  detail.value = null; error.value = null
  try { detail.value = await json(`/api/jobs/${j.id}`) }
  catch (e: any) { error.value = String(e) }
}

const imp = (scheme: string) => detail.value?.result?.[scheme]?.imp_raw || []
const norm = (a: number[]) => { const mx = Math.max(...a, 1e-9); return a.map(x => x / mx) }
const keptSet = () => new Set(detail.value?.result?.oracle_kept || [])
</script>

<template>
  <div>
    <div class="row" style="justify-content:space-between">
      <h1>نتایج (تاریخچهٔ اجراها)</h1>
      <button class="sm" @click="load">تازه‌سازی</button>
    </div>
    <p class="muted small">هر اجرا بهصورت JSON در <code>{{ $config.public.apiBase }}</code> روی دیسکِ سرور ذخیره می‌شود و از اینجا قابل بازخوانی است.</p>
    <div v-if="error" class="errorbox" style="margin-bottom:16px">{{ error }}</div>

    <div class="grid cols-2">
      <div class="card">
        <table>
          <tr><th>job</th><th>وضعیت</th><th>مدل</th></tr>
          <tr v-for="j in jobs" :key="j.id" style="cursor:pointer" @click="open(j)">
            <td class="mono small">{{ j.id }}</td>
            <td><span class="status-dot" :class="j.status" />{{ j.status }}</td>
            <td class="small">{{ j.params?.model_id || '' }}</td>
          </tr>
        </table>
      </div>

      <div v-if="detail" class="card">
        <template v-if="detail.result">
          <h2>{{ detail.result.dataset }} · row {{ detail.result.row_idx }}</h2>
          <p class="small muted">N={{ detail.result.N }} · m={{ detail.result.m }} · frac={{ detail.result.frac }} · runtime={{ detail.result.runtime_s }}s</p>
          <div style="line-height:1.9; margin:8px 0">
            <span v-for="(t,i) in detail.result.tokens" :key="i"
                  class="tok" :style="{ background:`rgba(125,107,255,${0.12+0.85*(norm(imp('evict'))[i]??0)})` }"
                  :class="{ kept: keptSet().includes(i) }">{{ t }}</span>
          </div>
          <table>
            <tr><th>سیاست</th><th>ΔNLL</th></tr>
            <tr v-for="p in detail.result.policies?.policies" :key="p.policy">
              <td class="mono">{{ p.policy }}</td>
              <td class="mono" :style="{color: p.delta_nll<=0?'var(--good)':'var(--warn)'}">{{ p.delta_nll > 0 ? '+' : '' }}{{ p.delta_nll }}</td>
            </tr>
          </table>
        </template>
        <template v-else>
          <p class="muted">{{ detail.status === 'error' ? 'خطا: ' + (detail.error || '').slice(0, 500) : 'در حال اجرا…' }}</p>
        </template>
      </div>
    </div>
  </div>
</template>
