<script setup lang="ts">
const { json } = useApi()
const models = ref<any[]>([])
const error = ref<string | null>(null)
const filter = ref('')

onMounted(async () => {
  try { models.value = (await json('/api/models')).models }
  catch (e: any) { error.value = String(e) }
})

const shown = computed(() => models.value.filter((m) => !filter.value || m.id.includes(filter.value)))
</script>

<template>
  <div>
    <h1>مدل‌ها</h1>
    <p class="muted small">پارامترهای معماری از <code>config.json</code> واقعی (کش) یا HF Hub خوانده می‌شوند. «کششده» یعنی وزن‌ها روی دیسک هستند و بدون اینترنت لود می‌شوند.</p>
    <div v-if="error" class="errorbox" style="margin-bottom:16px">{{ error }}</div>

    <div class="row" style="margin-bottom:14px">
      <div class="field" style="margin:0"><input v-model="filter" placeholder="فیلتر… (مثلاً gemma)" style="width:240px"></div>
      <span class="small muted">{{ shown.length }} مدل</span>
    </div>

    <div class="card">
      <table>
        <tr><th>مدل</th><th>کششده</th><th>لایه‌ها</th><th>KV heads</th><th>context</th><th>پارامتر</th><th>نوع</th></tr>
        <tr v-for="m in shown" :key="m.id">
          <td class="mono">{{ m.id }}</td>
          <td><span class="badge" :class="m.cached ? 'green' : 'gray'">{{ m.cached ? 'بله' : 'خیر' }}</span></td>
          <td class="mono">{{ m.layers ?? '—' }}</td>
          <td class="mono">{{ m.kv_heads ?? '—' }}</td>
          <td class="mono">{{ m.context ?? '—' }}</td>
          <td class="mono">{{ m.params ?? '—' }}</td>
          <td class="small muted">{{ (m.model_type || m.architectures?.[0] || '').slice(0, 26) }}</td>
        </tr>
      </table>
    </div>
  </div>
</template>
