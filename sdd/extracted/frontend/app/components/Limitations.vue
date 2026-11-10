<script setup lang="ts">
defineProps<{ items?: { key: string; text: string }[]; warnings?: string[] }>()
</script>
<template>
  <div v-if="items?.length || warnings?.length" class="space-y-2">
    <UAlert v-for="w in warnings" :key="w" color="warning" variant="subtle" icon="i-lucide-triangle-alert" :description="w" />
    <UAlert color="neutral" variant="subtle" icon="i-lucide-info" title="محدودیت‌های این نتیجه (برای تفسیر درست)">
      <template #description><ul class="list-disc ps-5 leading-7"><li v-for="l in items" :key="l.key">{{ l.text }}</li></ul></template>
    </UAlert>
  </div>
</template>
