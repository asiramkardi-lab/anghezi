<script setup lang="ts">
const { job, error, progress, pct, submit, cancel } = useJob()
const form = reactive({ model_id: '', prompt: '', m: 32, semantics: 'remove', max_tokens: 1024, truncate: false })
const sems = [{ label: 'remove — حذف فیزیکی (پیشنهادی)', value: 'remove' }, { label: 'mask — پنهان از KV cache', value: 'mask' }, { label: 'zero — صفرکردن بردار', value: 'zero' }]
const valid = computed(() => form.model_id.trim() && form.prompt.trim().length > 0)
const sample = () => { form.model_id ||= 'sshleifer/tiny-gpt2'; form.prompt = 'The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is' }
const run = (force = false) => submit('oracle', { ...form, model_id: form.model_id.trim() }, force)
const running = computed(() => !!job.value && ['queued', 'running'].includes(job.value.status))
</script>
<template>
  <div class="space-y-5">
    <h1 class="text-xl font-bold">اهمیت token‌ها برای یک prompt</h1>
    <UCard>
      <form class="grid gap-4 md:grid-cols-2" @submit.prevent="run()">
        <UFormField label="مدل (HuggingFace)" help="مثال: google/gemma-3-4b-pt" class="md:col-span-2">
          <UInput v-model="form.model_id" class="w-full" dir="ltr" placeholder="org/model" />
        </UFormField>
        <UFormField label="prompt" class="md:col-span-2" :help="`برای هر token یک اجرای مدل لازم است؛ متن بلندتر = زمان بیشتر.`">
          <UTextarea v-model="form.prompt" :rows="6" class="w-full" dir="auto" />
        </UFormField>
        <UFormField label="روش حذف"><USelect v-model="form.semantics" :items="sems" class="w-full" /></UFormField>
        <UFormField label="طول ادامه (m)" help="۱ تا ۵۱۲"><UInputNumber v-model="form.m" :min="1" :max="512" class="w-full" /></UFormField>
        <details class="md:col-span-2"><summary class="cursor-pointer text-sm text-muted">تنظیمات پیشرفته</summary>
          <div class="mt-3 grid gap-4 md:grid-cols-2">
            <UFormField label="سقف token"><UInputNumber v-model="form.max_tokens" :min="8" :max="32768" class="w-full" /></UFormField>
            <UFormField label="برش خودکار اگر طولانی‌تر بود"><USwitch v-model="form.truncate" /></UFormField>
          </div></details>
        <div class="flex gap-2 md:col-span-2">
          <UButton type="submit" :disabled="!valid || running" :loading="running" icon="i-lucide-play">محاسبه</UButton>
          <UButton variant="outline" color="neutral" type="button" @click="sample">نمونه</UButton>
        </div>
      </form>
    </UCard>
    <UAlert v-if="error" color="error" variant="subtle" icon="i-lucide-triangle-alert" :description="error" />
    <JobProgress :job="job" :pct="pct" :message="progress.message" @cancel="cancel" />
    <OracleResult v-if="job?.status === 'succeeded' && job.result" :result="job.result" :id="job.id" />
    <UAlert v-if="!job && !error" color="neutral" variant="subtle" icon="i-lucide-info"
            description="هنوز چیزی اجرا نشده. «نمونه» را بزنید، مدل را بنویسید و «محاسبه» را بزنید." />
  </div>
</template>
