<script setup lang="ts">
import type { Job } from '~/composables/useJob'
defineProps<{ job: Job | null; pct: number | null; message?: string }>()
defineEmits<{ cancel: [] }>()
</script>
<template>
  <UCard v-if="job" role="status" aria-live="polite">
    <div class="flex flex-wrap items-center gap-3">
      <UBadge :color="STATUS[job.status]?.color" variant="subtle">{{ STATUS[job.status]?.label ?? job.status }}</UBadge>
      <span v-if="job.reused" class="text-sm text-muted">نتیجهٔ قبلیِ همین پیکربندی (بدون اجرای دوباره)</span>
      <span class="flex-1 text-sm text-muted">{{ message }}</span>
      <UButton v-if="['queued', 'running'].includes(job.status)" color="neutral" variant="outline" size="sm"
               icon="i-lucide-square" @click="$emit('cancel')">لغو</UButton>
    </div>
    <UProgress v-if="['queued', 'running'].includes(job.status)" class="mt-3"
               :model-value="job.status === 'queued' ? null : pct" />
    <p v-if="job.status === 'queued'" class="mt-2 text-sm text-muted">کار در صف است؛ فقط یک کار هم‌زمان روی GPU اجرا می‌شود.</p>
    <UAlert v-if="job.error" class="mt-3" color="error" variant="subtle" icon="i-lucide-triangle-alert" :description="job.error" />
  </UCard>
</template>
