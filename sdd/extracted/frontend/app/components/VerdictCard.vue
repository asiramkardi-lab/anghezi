<script setup lang="ts">
const props = defineProps<{ verdict: any }>()
const v = computed(() => VERDICTS[props.verdict.label] ?? VERDICTS.no_signal!)
const bars = computed(() => {
  const m = Math.max(1e-9, props.verdict.mean_top ?? 0, props.verdict.mean_random ?? 0, props.verdict.mean_bottom ?? 0)
  return [
    { k: 'حذف «مهم‌ها»', v: props.verdict.mean_top, c: 'bg-primary' },
    { k: 'حذف تصادفی', v: props.verdict.mean_random, c: 'bg-warning' },
    { k: 'حذف «بی‌اهمیت‌ها»', v: props.verdict.mean_bottom, c: 'bg-success' },
  ].map(b => ({ ...b, w: Math.max(2, Math.round(((b.v ?? 0) / m) * 100)) }))
})
</script>
<template>
  <UCard>
    <div class="flex items-center gap-3">
      <UIcon :name="v.icon" class="size-8" />
      <div>
        <h3 class="text-lg font-bold">حکم: {{ v.title }}</h3>
        <p class="text-sm text-muted">بر پایهٔ {{ verdict.n }} آیتم معتبر</p>
      </div>
    </div>
    <p class="mt-3 leading-7">{{ v.text }}</p>
    <div class="mt-4 space-y-2" role="img" aria-label="میانگین افزایش خطا برای سه نوع حذف">
      <div v-for="b in bars" :key="b.k" class="flex items-center gap-2 text-sm">
        <span class="w-32 shrink-0">{{ b.k }}</span>
        <div class="h-3 flex-1 rounded bg-elevated"><div class="h-3 rounded" :class="b.c" :style="{ width: b.w + '%' }" /></div>
        <span class="w-16 text-end tabular-nums">{{ f(b.v) }}</span>
      </div>
    </div>
    <dl class="mt-4 grid grid-cols-1 gap-2 text-sm sm:grid-cols-3">
      <div><UTooltip :text="GLOSSARY.p"><dt class="text-muted underline decoration-dotted">p (مهم &gt; تصادفی)</dt></UTooltip><dd class="tabular-nums">{{ f(verdict.p_top_gt_random, 4) }}</dd></div>
      <div><dt class="text-muted">p (تصادفی &gt; بی‌اهمیت)</dt><dd class="tabular-nums">{{ f(verdict.p_random_gt_bottom, 4) }}</dd></div>
      <div><dt class="text-muted">ترتیب کامل رعایت شد؟</dt><dd>{{ verdict.order_ok ? 'بله' : 'خیر' }}</dd></div>
    </dl>
  </UCard>
</template>
