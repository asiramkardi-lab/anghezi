<script setup lang="ts">
const { json } = useApi()
const datasets = ref<any[]>([])
const error = ref<string | null>(null)
const preview = ref<any>(null)
const busyPreview = ref(false)

onMounted(async () => {
  try { datasets.value = (await json('/api/datasets')).datasets }
  catch (e: any) { error.value = String(e) }
})

async function showPreview(d: any) {
  busyPreview.value = true; error.value = null
  try {
    const split = d.split || 'test'
    preview.value = await json(`/api/datasets/preview?dataset=${encodeURIComponent(d.id)}&split=${encodeURIComponent(split)}&n=5`)
  } catch (e: any) { error.value = String(e) }
  finally { busyPreview.value = false }
}
</script>

<template>
  <div>
    <h1>دیتاست‌های واقعی</h1>
    <p class="muted small">فهرست از کش محلی + ابردادهٔ Hugging Face. دکمهٔ «پیش‌نمایش» ردیف‌های واقعی را (از کش یا dataset-server) می‌آورد — همان داده‌ای که معیار مرجع بهینه روی آن اجرا می‌شود.</p>
    <div v-if="error" class="errorbox" style="margin-bottom:16px">{{ error }}</div>

    <div class="card">
      <table>
        <tr><th>دیتاست</th><th>موجود در کش</th><th>preset</th><th>دانلودها</th><th></th></tr>
        <tr v-for="d in datasets" :key="d.id">
          <td class="mono">{{ d.id }}</td>
          <td><span class="badge" :class="d.cached ? 'green' : 'gray'">{{ d.cached ? 'کششده' : 'آنلاین' }}</span></td>
          <td class="small muted">{{ d.preset || '—' }}</td>
          <td class="mono small">{{ d.downloads ?? '—' }}</td>
          <td><button class="sm" :disabled="busyPreview" @click="showPreview(d)">پیش‌نمایش</button></td>
        </tr>
      </table>
    </div>

    <div v-if="preview" class="card">
      <div class="row" style="justify-content:space-between">
        <h2>پیش‌نمایش {{ preview.dataset }} ({{ preview.split }}) — از {{ preview.from }}</h2>
        <button class="sm" @click="preview = null">بستن</button>
      </div>
      <p class="small muted">ستون ورودی (prompt): <code>{{ preview.prompt_key }}</code> · ستون خروجی مرجع (reference output / gold): <code>{{ preview.answer_key }}</code></p>
      <div v-for="(r, i) in preview.rows" :key="i" class="card" style="background:var(--bg2); padding:12px 14px">
        <div class="small muted" style="margin-bottom:6px">ردیف {{ i + 1 }}</div>
        <p class="small mono ltr" style="white-space:pre-wrap">{{ r[preview.prompt_key] }}</p>
        <p v-if="r[preview.answer_key]" class="small mono ltr muted" style="white-space:pre-wrap; border-top:1px dashed var(--border); padding-top:6px">خروجی مرجع: {{ r[preview.answer_key] }}</p>
      </div>
    </div>
  </div>
</template>
