<script setup lang="ts">
const props = defineProps<{ tokens: { i: number; text: string; is_sink: boolean; score: number | null; rank: number | null }[]; topK?: number }>()
const max = computed(() => Math.max(1e-12, ...props.tokens.map(t => t.score ?? 0)))
const sel = ref<number | null>(null)
const style = (t: any) => t.score == null ? {} :
  { background: `color-mix(in oklab, var(--ui-primary) ${Math.round(Math.sqrt(t.score / max.value) * 85)}%, transparent)` }
const isTop = (t: any) => props.topK && t.rank != null && t.rank <= props.topK
</script>
<template>
  <div>
    <div class="mb-2 flex flex-wrap items-center gap-3 text-xs text-muted" aria-hidden="true">
      <span>کم‌اهمیت</span>
      <span class="h-2 w-28 rounded" style="background:linear-gradient(to right,transparent,var(--ui-primary))" />
      <span>مهم</span>
      <span class="inline-flex items-center gap-1"><UIcon name="i-lucide-lock" /> token‌های قفل (SINK)</span>
    </div>
    <div dir="ltr" class="tok rounded-lg border border-default p-3 leading-8 text-start font-mono text-sm" tabindex="0"
         aria-label="نقشهٔ حرارتی اهمیت token‌ها">
      <span v-for="t in tokens" :key="t.i" class="cursor-pointer rounded px-0.5"
            :class="[t.is_sink ? 'bg-elevated text-muted underline decoration-dotted' : '', isTop(t) ? 'ring-1 ring-primary' : '', sel === t.i ? 'outline outline-2 outline-primary' : '']"
            :style="style(t)" :title="t.is_sink ? 'SINK: بدون نمره' : `رتبه ${t.rank} · نمره ${t.score?.toFixed(4)}`"
            @click="sel = t.i">{{ t.text }}</span>
    </div>
    <p v-if="sel != null" class="mt-2 text-sm">
      token #{{ sel }}: <bdi class="font-mono">{{ JSON.stringify(tokens[sel]?.text) }}</bdi> —
      <template v-if="tokens[sel]?.is_sink">قفل‌شده (SINK)، بدون نمره</template>
      <template v-else>رتبه {{ tokens[sel]?.rank }} · نمره {{ f(tokens[sel]?.score, 5) }}</template>
    </p>
  </div>
</template>
