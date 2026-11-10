<script setup lang="ts">
const { call } = useApi()
const health = ref<any>(null); const offline = ref(false)
onMounted(async () => { try { health.value = await call('/api/v1/health') } catch { offline.value = true } })
const steps = [
  { to: '/oracle', icon: 'i-lucide-scan-search', t: '۱. ببین هر token چقدر مهم است', d: 'یک prompt بدهید؛ نقشهٔ حرارتی اهمیت هر token را با حذف واقعی آن می‌بینید.' },
  { to: '/verify', icon: 'i-lucide-shield-check', t: '۲. معیار را اعتبارسنجی کن', d: 'حذف گروهی ۲۰٪ مهم‌ترین، تصادفی و بی‌اهمیت‌ترین‌ها؛ حکم آماری با توضیح ساده.' },
  { to: '/jobs', icon: 'i-lucide-list-checks', t: '۳. کارهای اجراشده', d: 'صف، پیشرفت زنده، لغو و نتایج قبلی.' },
]
const glossary = Object.entries(GLOSSARY).map(([k, v]) => ({ label: k, content: v }))
</script>
<template>
  <div class="space-y-6">
    <section>
      <h1 class="text-2xl font-bold">اهمیت‌سنجی علّی token‌ها</h1>
      <p class="mt-2 max-w-3xl leading-8 text-muted">هر token را واقعاً حذف می‌کنیم و می‌سنجیم پیش‌بینی مدل چقدر عوض می‌شود. این رتبه‌بندی داوری است برای روش‌های حذف KV cache.</p>
    </section>
    <UAlert v-if="offline" color="error" variant="subtle" icon="i-lucide-plug-zap" title="بک‌اند در دسترس نیست"
            description="دستور: uvicorn futurekl.api.app:create_app --factory --port 8001" />
    <UAlert v-else-if="health" color="success" variant="subtle" icon="i-lucide-server"
            :title="health.cuda ? `GPU آماده: ${health.gpus.join('، ')}` : 'GPU یافت نشد؛ اجرا روی CPU (کند)'"
            :description="`کارهای در انتظار/در حال اجرا: ${health.pending_jobs}`" />
    <div class="grid gap-4 md:grid-cols-3">
      <UCard v-for="s in steps" :key="s.to" class="transition hover:ring-2 hover:ring-primary">
        <NuxtLink :to="s.to" class="block space-y-2"><UIcon :name="s.icon" class="size-6 text-primary" />
          <h2 class="font-bold">{{ s.t }}</h2><p class="text-sm leading-7 text-muted">{{ s.d }}</p></NuxtLink>
      </UCard>
    </div>
    <UCard><template #header><h2 class="font-bold">واژه‌نامهٔ سریع</h2></template><UAccordion :items="glossary" /></UCard>
  </div>
</template>
