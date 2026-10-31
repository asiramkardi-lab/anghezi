<script setup lang="ts">
const { get } = useApi()
const findings = ref<any>(null); const proposal = ref('')
const fErr = ref(''); const pErr = ref('')
const copied = ref(false)

onMounted(async () => {
  try { findings.value = await get('/api/findings') } catch (e: any) { fErr.value = e.message || String(e) }
  try { proposal.value = await (await fetch(useApi().base + '/api/proposal')).text() } catch (e: any) { pErr.value = e.message || String(e) }
})

async function copyText(t: string) {
  try { await navigator.clipboard.writeText(t); copied.value = true; setTimeout(() => (copied.value = false), 1500) } catch {}
}
function download(t: string, name: string, mime: string) {
  const b = new Blob([t], { type: mime }); const a = document.createElement('a')
  a.href = URL.createObjectURL(b); a.download = name; a.click(); URL.revokeObjectURL(a.href)
}
</script>

<template>
  <h1>تب دمو — رجیستری یافته‌ها (F1..F9 واقعی) و استودیوی پروپوزال</h1>
  <p class="muted">یافته‌ها به‌صورت خودکار از نتایج ذخیره‌شده ساخته می‌شوند و هر عدد به prune واقعی `results/&lt;job_id&gt;.json` ارجاع دارد. متن پروپوزال قابل کپی/دانلود است — اعداد را دستی عوض نکن.</p>

  <div class="grid2">
    <div class="card">
      <h3>یافته‌های اندازه‌گیری‌شده</h3>
      <div v-if="fErr" class="warn small">{{ fErr }}</div>
      <p v-if="findings && !findings.n_jobs" class="muted small">{{ findings.note }}</p>
      <div v-for="(f, i) in (findings?.findings || [])" :key="i" class="finding">
        <div class="fhead"><b class="mono">F{{ i + 1 }}</b> <span class="muted small">↳ {{ f.evidence }} .json · {{ f.model_dataset }}</span></div>
        <p class="small">{{ f.claim_fa }}</p>
        <p class="small muted">{{ f.claim_en }}</p>
      </div>
      <p v-if="findings" class="small muted">تعداد جاب موفق: {{ findings.n_jobs }} · آخرین: {{ findings.latest_job }}</p>
    </div>

    <div class="card">
      <h3>پیش‌نویس پروپوزال (خودکار)</h3>
      <div v-if="pErr" class="warn small">{{ pErr }}</div>
      <pre class="proposal">{{ proposal }}</pre>
      <button class="btn" @click="copyText(proposal)">{{ copied ? '✔ کپی شد' : '📋 کپی' }}</button>
      <button class="btn" @click="download(proposal, 'proposal.md', 'text/markdown')">⬇ دانلود .md</button>
    </div>
  </div>
</template>

<style scoped>
.finding { background: var(--bg2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-bottom: 10px; }
.fhead { display: flex; gap: 10px; align-items: baseline; margin-bottom: 4px; }
.proposal { white-space: pre-wrap; background: var(--bg2); border: 1px solid var(--border); border-radius: 8px; padding: 12px; max-height: 420px; overflow: auto; font-size: 12px; direction: rtl; text-align: right; }
</style>
