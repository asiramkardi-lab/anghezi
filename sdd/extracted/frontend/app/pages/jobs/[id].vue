<script setup lang="ts">
const id = useRoute().params.id as string
const { job, error, progress, pct, load, cancel } = useJob()
onMounted(() => load(id))
</script>
<template>
  <div class="space-y-4">
    <div class="flex items-center gap-2"><UButton to="/jobs" variant="ghost" color="neutral" icon="i-lucide-arrow-right">کارها</UButton>
      <h1 class="text-xl font-bold">کار {{ id.slice(0, 8) }}</h1></div>
    <UAlert v-if="error" color="error" variant="subtle" :description="error" />
    <JobProgress :job="job" :pct="pct" :message="progress.message" @cancel="cancel" />
    <template v-if="job?.status === 'succeeded' && job.result">
      <OracleResult v-if="job.kind === 'oracle'" :result="job.result" :id="job.id" />
      <SanityResult v-else-if="job.kind === 'verify.sanity'" :result="job.result" />
      <UCard v-else><pre dir="ltr" class="overflow-auto text-xs">{{ JSON.stringify(job.result, null, 2) }}</pre></UCard>
    </template>
  </div>
</template>
