<script setup lang="ts">
const { job, error, progress, pct, submit, cancel } = useJob()
const form = reactive({ model_id: '', itemsText: '', m: 32, semantics: 'remove', frac: 0.2, seed: 11, max_tokens: 1024 })
const items = computed(() => form.itemsText.split(/\n\s*---\s*\n/).map(s => s.trim()).filter(Boolean))
const valid = computed(() => form.model_id.trim() && items.value.length >= 5)
const fracs = [{ label: '۱۰٪', value: 0.1 }, { label: '۲۰٪ (پیش‌فرض)', value: 0.2 }, { label: '۳۰٪', value: 0.3 }]
const sems = [{ label: 'remove', value: 'remove' }, { label: 'mask', value: 'mask' }, { label: 'zero', value: 'zero' }]
const sample = () => { form.model_id ||= 'sshleifer/tiny-gpt2'
  form.itemsText = Array.from({ length: 5 }, (_, i) => `Note ${i}: the secret code is ${1000 + i * 37}. Many unrelated words follow here. What is the code?`).join('\n---\n') }
const run = () => submit('verify.sanity', { model_id: form.model_id.trim(), items: items.value, m: form.m, semantics: form.semantics, frac: form.frac, seed: form.seed, max_tokens: form.max_tokens })
const running = computed(() => !!job.value && ['queued', 'running'].includes(job.value.status))
</script>
<template>
  <div class="space-y-5">
    <div><h1 class="text-xl font-bold">اعتبارسنجی معیار (sanity)</h1>
      <p class="mt-1 text-sm leading-7 text-muted">اگر معیار درست باشد، حذف ۲۰٪ «مهم‌ترین» باید بیش از حذف تصادفی و آن هم بیش از حذف «بی‌اهمیت‌ترین‌ها» به مدل آسیب بزند.</p></div>
    <UCard>
      <form class="grid gap-4 md:grid-cols-2" @submit.prevent="run">
        <UFormField label="مدل" class="md:col-span-2"><UInput v-model="form.model_id" dir="ltr" class="w-full" placeholder="org/model" /></UFormField>
        <UFormField label="آیتم‌ها" class="md:col-span-2" :help="`هر آیتم یک prompt؛ آیتم‌ها را با خطی شامل --- جدا کنید. تعداد فعلی: ${items.length} (حداقل ۵)`"
                    :error="form.itemsText && items.length < 5 ? 'حداقل ۵ آیتم لازم است' : undefined">
          <UTextarea v-model="form.itemsText" :rows="8" class="w-full" dir="auto" /></UFormField>
        <UFormField label="سهم حذف"><USelect v-model="form.frac" :items="fracs" class="w-full" /></UFormField>
        <UFormField label="روش حذف"><USelect v-model="form.semantics" :items="sems" class="w-full" /></UFormField>
        <details class="md:col-span-2"><summary class="cursor-pointer text-sm text-muted">تنظیمات پیشرفته</summary>
          <div class="mt-3 grid gap-4 md:grid-cols-3">
            <UFormField label="m"><UInputNumber v-model="form.m" :min="1" :max="512" /></UFormField>
            <UFormField label="seed"><UInputNumber v-model="form.seed" /></UFormField>
            <UFormField label="سقف token (prompt کوتاه ⇒ خطر اشباع)"><UInputNumber v-model="form.max_tokens" :min="16" :max="32768" /></UFormField>
          </div></details>
        <div class="flex gap-2 md:col-span-2">
          <UButton type="submit" icon="i-lucide-play" :disabled="!valid || running" :loading="running">اجرای آزمون</UButton>
          <UButton variant="outline" color="neutral" type="button" @click="sample">نمونهٔ آماده</UButton>
        </div>
      </form>
    </UCard>
    <UAlert v-if="error" color="error" variant="subtle" icon="i-lucide-triangle-alert" :description="error" />
    <JobProgress :job="job" :pct="pct" :message="progress.message" @cancel="cancel" />
    <SanityResult v-if="job?.status === 'succeeded' && job.result" :result="job.result" />
  </div>
</template>
