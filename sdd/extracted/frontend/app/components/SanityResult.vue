<script setup lang="ts">
defineProps<{ result: any }>()
const columns = [
  { accessorKey: 'index', header: '#' }, { accessorKey: 'n_tokens', header: 'طول' }, { accessorKey: 'm_eff', header: 'm_eff' },
  { accessorKey: 'dnll_top', header: 'ΔNLL مهم', cell: ({ row }: any) => f(row.original.dnll_top) },
  { accessorKey: 'dnll_random', header: 'ΔNLL تصادفی', cell: ({ row }: any) => f(row.original.dnll_random) },
  { accessorKey: 'dnll_bottom', header: 'ΔNLL بی‌اهمیت', cell: ({ row }: any) => f(row.original.dnll_bottom) },
  { accessorKey: 'skipped_reason', header: 'وضعیت', cell: ({ row }: any) => row.original.skipped_reason ?? 'ok' },
]
</script>
<template>
  <div class="space-y-4">
    <VerdictCard :verdict="result.verdict" />
    <Limitations :items="result.limitations" :warnings="result.warnings" />
    <UCard><template #header><h3 class="font-bold">جزئیات هر آیتم</h3></template>
      <div class="overflow-x-auto" dir="ltr"><UTable :data="result.items" :columns="columns" /></div>
    </UCard>
  </div>
</template>
