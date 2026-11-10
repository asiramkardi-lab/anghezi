<script setup lang="ts">
const { call } = useApi()
const jobs = ref<any[]>([]); const error = ref<string | null>(null); let t: any
async function load() { try { jobs.value = await call('/api/v1/jobs?limit=100'); error.value = null } catch (e: any) { error.value = e.message } }
onMounted(() => { load(); t = setInterval(load, 3000) }); onBeforeUnmount(() => clearInterval(t))
const kindLabel = (k: string) => ({ oracle: 'اهمیت token', 'verify.sanity': 'اعتبارسنجی' } as any)[k] ?? k
const date = (s?: number) => (s ? new Date(s * 1000).toLocaleString('fa-IR') : '—')
</script>
<template>
  <div class="space-y-4">
    <h1 class="text-xl font-bold">کارها</h1>
    <UAlert v-if="error" color="error" variant="subtle" :description="error" />
    <UAlert v-else-if="!jobs.length" color="neutral" variant="subtle" icon="i-lucide-inbox" description="هنوز کاری ثبت نشده است." />
    <div class="space-y-2">
      <NuxtLink v-for="j in jobs" :key="j.id" :to="`/jobs/${j.id}`">
        <UCard class="transition hover:ring-2 hover:ring-primary"><div class="flex flex-wrap items-center gap-3">
          <UBadge :color="STATUS[j.status]?.color" variant="subtle">{{ STATUS[j.status]?.label }}</UBadge>
          <span class="font-medium">{{ kindLabel(j.kind) }}</span>
          <span class="text-sm text-muted" dir="ltr">{{ j.params?.model_id }}</span>
          <span class="flex-1" /><span v-if="j.status === 'running'" class="text-sm tabular-nums">{{ j.done }}/{{ j.total }}</span>
          <span class="text-xs text-muted">{{ date(j.created_at) }}</span></div></UCard>
      </NuxtLink>
    </div>
  </div>
</template>
