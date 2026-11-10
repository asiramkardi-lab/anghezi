<script setup lang="ts">
const links = [
  { to: '/', label: 'شروع' }, { to: '/oracle', label: 'اهمیت token‌ها' },
  { to: '/verify', label: 'اعتبارسنجی معیار' }, { to: '/jobs', label: 'کارها' },
]
</script>
<template>
  <UApp>
    <header class="sticky top-0 z-10 border-b border-default bg-default/80 backdrop-blur">
      <UContainer class="flex h-14 items-center gap-3">
        <NuxtLink to="/" class="font-bold">Future-KL</NuxtLink>
        <nav class="flex flex-1 gap-1 overflow-x-auto" aria-label="ناوبری اصلی">
          <UButton v-for="l in links" :key="l.to" :to="l.to" variant="ghost" color="neutral" size="sm">{{ l.label }}</UButton>
        </nav>
        <UColorModeButton />
      </UContainer>
    </header>
    <UContainer class="py-6"><NuxtPage /></UContainer>
  </UApp>
</template>
