<script setup lang="ts">
const props = defineProps<{ result: any; id?: string }>()
const top = computed(() => [...props.result.tokens].filter((t: any) => t.rank).sort((a: any, b: any) => a.rank - b.rank).slice(0, 10))
function download() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([JSON.stringify(props.result, null, 2)], { type: 'application/json' }))
  a.download = `oracle-${props.id ?? 'result'}.json`; a.click(); URL.revokeObjectURL(a.href)
}
</script>
<template>
  <div class="space-y-4">
    <div class="flex flex-wrap items-center gap-2">
      <UTooltip text="تعداد token‌های prompt"><UBadge variant="subtle">{{ result.n_tokens }} token</UBadge></UTooltip>
      <UTooltip :text="GLOSSARY.m_eff"><UBadge variant="subtle" color="info">m_eff = {{ result.m_eff }}</UBadge></UTooltip>
      <UBadge variant="subtle" color="neutral">{{ result.timing_s }} ثانیه</UBadge>
      <UBadge v-if="result.truncated" color="warning" variant="subtle">برش‌خورده</UBadge>
      <span class="flex-1" />
      <UButton size="sm" variant="outline" color="neutral" icon="i-lucide-download" @click="download">دانلود JSON</UButton>
    </div>
    <Limitations :items="result.limitations" :warnings="result.warnings" />
    <UCard><template #header><h3 class="font-bold">نقشهٔ اهمیت (۱۰ token برتر قاب‌دارند)</h3></template><TokenHeatmap :tokens="result.tokens" :top-k="10" /></UCard>
    <UCard>
      <template #header><h3 class="font-bold">۱۰ token مهم‌تر</h3></template>
      <ol class="grid gap-1 sm:grid-cols-2" dir="ltr">
        <li v-for="t in top" :key="t.i" class="flex justify-between gap-3 rounded px-2 py-1 odd:bg-elevated/50">
          <span class="tok font-mono">#{{ t.i }} {{ JSON.stringify(t.text) }}</span><span class="tabular-nums">{{ f(t.score, 4) }}</span>
        </li>
      </ol>
    </UCard>
    <UCard><template #header><h3 class="font-bold">ادامهٔ مرجع (Y)</h3></template><p dir="auto" class="tok leading-7">{{ result.continuation_text }}</p></UCard>
  </div>
</template>
