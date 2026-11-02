<script setup lang="ts">
const { json } = useApi()
const status = ref<any>(null)
const models = ref<any[]>([])
const datasets = ref<any[]>([])
const jobs = ref<any[]>([])
const error = ref<string | null>(null)

onMounted(async () => {
  try {
    const [s, ms, ds, js] = await Promise.all([
      json('/api/status'), json('/api/models'), json('/api/datasets'), json('/api/jobs?limit=6'),
    ])
    status.value = s; models.value = ms.models; datasets.value = ds.datasets; jobs.value = js.jobs
  } catch (e: any) { error.value = String(e) }
})
</script>

<template>
  <div>
    <h1>نمای کلی</h1>
    <p class="muted">نسخهٔ واقعیِ “Future-KL Lab”: بک‌اند FastAPI که مدل و دیتاست را cache-first از Hugging Face (کش CEPHFS) می‌خواند و معیار مرجع بهینه را با بازمحاسبهٔ logits اجرا می‌کند؛ فرانت Nuxt 4.</p>

    <div v-if="error" class="errorbox" style="margin-bottom:16px">{{ error }}</div>

    <template v-if="status">
      <div class="grid cols-4" style="margin-bottom:16px">
        <div class="card metric"><span class="k">دستگاه</span><span class="v" style="font-size:15px">{{ status.device }}</span></div>
        <div class="card metric"><span class="k">کش HF (CEPHFS)</span><span class="v" :style="{color: status.hf_cache_exists?'var(--good)':'var(--bad)'}">{{ status.hf_cache_exists ? 'فعال' : 'غیرفعال' }}</span></div>
        <div class="card metric"><span class="k">مدل‌های کش‌شده</span><span class="v">{{ models.filter?.((m:any)=>m.cached).length || '—' }}</span></div>
        <div class="card metric"><span class="k">دیتاست‌های کش‌شده</span><span class="v">{{ datasets.filter?.((d:any)=>d.cached).length || '—' }}</span></div>
      </div>

      <div class="grid cols-2">
        <div class="card">
          <h2>مسیرها</h2>
          <table>
            <tr><td class="muted">HF_HOME</td><td class="mono small">{{ status.hf_home }}</td></tr>
            <tr><td class="muted">نتایج</td><td class="mono small">{{ status.results_dir }}</td></tr>
            <tr><td class="muted">مدل پیش‌فرض</td><td class="mono small">{{ status.default_model }}</td></tr>
          </table>
        </div>
        <div class="card">
          <h2>آخرین اجراها</h2>
          <table>
            <tr v-if="!jobs.length"><td class="muted">هنوز اجرایی نبوده</td></tr>
            <template v-else>
              <tr><th>id</th><th>وضعیت</th></tr>
              <tr v-for="j in jobs" :key="j.id">
                <td class="mono small">{{ j.id }}</td>
                <td><span class="status-dot" :class="j.status" />{{ j.status }}</td>
              </tr>
            </template>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>شروع سریع — ۶ برگهٔ اصلی</h2>
        <ol class="small" style="margin:6px 0; padding-right:20px">
          <li><NuxtLink to="/playground"><b>اجرا و اثر پارامترها</b></NuxtLink> — یک نمونه را اجرا کن و اثر frac/m/متریک/دما را ببین.</li>
          <li><NuxtLink to="/oracle"><b>ایده ۶ (معیار مرجع بهینه + مقایسه)</b></NuxtLink> — همهٔ پارامترهای معیار مرجع بهینه، هر سه روش مداخله، و مقایسهٔ ΔNLL واقعی با روش‌های دیگر.</li>
          <li><NuxtLink to="/features"><b>وضعیت State (۵بُعدی)</b></NuxtLink> — بردار x_i = (α, ‖v‖₂, σ, H, pos) هر توکن + همبستگی‌ها با اهمیتِ معیار مرجع بهینه.</li>
          <li><NuxtLink to="/layers"><b>لایه‌ها و هدها</b></NuxtLink> — توجه دریافتی هر لایه/هد و گرم‌مپ ماتریس توجه واقعی.</li>
          <li><NuxtLink to="/test-set"><b>مجموعهٔ دادهٔ آزمون (Benchmark Test Set)</b></NuxtLink> — ساخت مجموعهٔ دادهٔ آزمون پیوست (synthetic + HF) و ارزیابی روش‌ها + نرخ بازیابی معیار.</li>
          <li><NuxtLink to="/verify"><b>تأیید</b></NuxtLink> — sanity / multi-Y stability / cross-model با معیارهای واقعی.</li>
        </ol>
      </div>
    </template>
    <p v-else class="muted">بارگذاری وضعیت بک‌اند…</p>
  </div>
</template>
