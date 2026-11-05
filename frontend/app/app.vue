<script setup lang="ts">
const { isOpen, activeEntry, open, close } = useGlossary()
const route = useRoute()

type Link = { to: string; label: string; icon: string; short?: string }
type Group = { title: string; items: Link[] }

const groups: Group[] = [
  {
    title: 'نمای کلی',
    items: [
      { to: '/', label: 'داشبورد', icon: '▦', short: 'داشبورد' },
      { to: '/flow', label: 'جریان ۳ مرحله‌ای (پرامپت→جنریت→ابلیشن→مهم)', icon: '➜', short: 'جریان' },
      { to: '/architecture', label: 'بازرس معماری و کش KV', icon: '⌗', short: 'بازرس معماری' },
    ],
  },
  {
    title: 'آزمایشگاه‌ها ۱–۶',
    items: [
      { to: '/playground', label: '۱ · اجرا و اثر پارامترها', icon: '✎', short: '۱ · پارامترها' },
      { to: '/oracle', label: '۲ · ایده ۶ (معیار مرجع بهینه + مقایسه)', icon: '◎', short: '۲ · ایده ۶' },
      { to: '/features', label: '۳ · وضعیت State (۵بُعدی)', icon: '◐', short: '۳ · وضعیت State' },
      { to: '/layers', label: '۴ · لایه‌ها و هدها', icon: '▤', short: '۴ · لایه‌ها و هدها' },
      { to: '/test-set', label: '۵ · مجموعهٔ دادهٔ آزمون', icon: '☰', short: '۵ · آزمون' },
      { to: '/verify', label: '۶ · تأیید (Verification)', icon: '✔', short: '۶ · تأیید' },
    ],
  },
  {
    title: 'بنچمارک و روش‌ها',
    items: [
      { to: '/generation', label: 'تولید واقعی', icon: '✱', short: 'تولید واقعی' },
      { to: '/stress', label: 'آزمون مقاومت (Stress)', icon: '⌁', short: 'Stress' },
      { to: '/benchmark', label: 'محکزنی روش‌ها (Benchmark)', icon: '▦', short: 'Benchmark' },
      { to: '/methods', label: 'کاتالوگ روش‌ها', icon: '⚙', short: 'کاتالوگ روش‌ها' },
      { to: '/learned', label: 'امتیازدهندهٔ آموخته (دانش‌آموز)', icon: '◈', short: 'یادگیری' },
      { to: '/papers', label: 'مقاله‌سنجی روش‌های رسمی', icon: '✍', short: 'مقاله‌سنجی' },
    ],
  },
  {
    title: 'داده و نتایج',
    items: [
      { to: '/datasets', label: 'دیتاست‌ها', icon: '▤', short: 'دیتاست‌ها' },
      { to: '/models', label: 'مدل‌ها', icon: '◈', short: 'مدل‌ها' },
      { to: '/results', label: 'نتایج', icon: '≡', short: 'نتایج' },
      { to: '/insights', label: 'تحلیل‌های عمیق', icon: '∞', short: 'تحلیل‌های عمیق' },
    ],
  },
  {
    title: 'مستندات',
    items: [
      { to: '/report', label: 'گزارشِ یکپارچۀ آزمایش‌ها', icon: '📑', short: 'گزارشِ آزمایش‌ها' },
      { to: '/findings', label: 'یافته‌ها و پروپوزال', icon: '✚', short: 'یافته‌ها' },
      { to: '/proposal', label: 'استودیوی پروپوزال', icon: '🎓', short: 'پروپوزال' },
      { to: '/imozuru', label: 'Imozuru (منابع)', icon: '❋', short: 'Imozuru' },
      { to: '/glossary', label: 'واژه‌نامه', icon: '📖', short: 'واژه‌نامه' },
    ],
  },
]

const flatLinks = groups.flatMap((g) => g.items)
const currentLink = computed(() => flatLinks.find((l) => l.to === route.path))
const currentGroup = computed(() => groups.find((g) => g.items.some((i) => i.to === route.path)))

/* ---- backend health pill ---- */
const { base } = useApi()
const health = ref<'checking' | 'ok' | 'down'>('checking')
let healthTimer: ReturnType<typeof setInterval> | undefined

async function checkHealth() {
  try {
    const ctrl = new AbortController()
    const t = setTimeout(() => ctrl.abort(), 4000)
    await fetch(`${base}/api/status`, { signal: ctrl.signal })
    clearTimeout(t)
    health.value = 'ok'
  } catch {
    health.value = 'down'
  }
}

/* ---- mobile sidebar ---- */
const sideOpen = ref(false)
watch(() => route.path, () => { sideOpen.value = false })

function onKeydown(e: KeyboardEvent) {
  if (e.key === 'Escape') sideOpen.value = false
}

onMounted(() => {
  checkHealth()
  healthTimer = setInterval(checkHealth, 20000)
  window.addEventListener('keydown', onKeydown)
})
onBeforeUnmount(() => {
  if (healthTimer) clearInterval(healthTimer)
  window.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <div class="layout">
    <div class="side-overlay" :class="{ show: sideOpen }" @click="sideOpen = false" />
    <aside class="sidebar" :class="{ open: sideOpen }">
      <div class="brand">
        <div class="logo">KL</div>
        <div><b>Future-KL Lab</b><small>اپ واقعی • FastAPI + Nuxt4</small></div>
      </div>
      <div class="side-scroll">
        <nav class="nav">
          <details v-for="g in groups" :key="g.title" class="nav-group" :open="g === currentGroup || undefined">
            <summary>{{ g.title }}</summary>
            <div class="nav-items">
              <NuxtLink v-for="l in g.items" :key="l.to" :to="l.to">
                <span class="muted">{{ l.icon }}</span>{{ l.label }}
              </NuxtLink>
            </div>
          </details>
        </nav>
      </div>
      <p class="small muted" style="margin:0;padding:10px 16px;border-top:1px solid var(--border)">
        هر عدد از اینجا از logits واقعی مدل روی دادهٔ واقعی اندازه‌گیری می‌شود — هیچ چیزی ساخته‌شده نیست.
      </p>
    </aside>

    <div style="min-width:0">
      <header class="topbar">
        <button class="hamburger" aria-label="منو" @click="sideOpen = !sideOpen">☰</button>
        <div class="crumbs">
          <span v-if="currentGroup">{{ currentGroup.title }}</span>
          <span v-if="currentGroup && currentLink" class="sep">/</span>
          <span class="cur">{{ currentLink ? currentLink.label : 'Future-KL Lab' }}</span>
        </div>
        <span style="flex:1" />
        <span class="backend-pill" :class="{ ok: health === 'ok', err: health === 'down' }"
              :title="base" @click="checkHealth" style="cursor:pointer">
          <span class="status-dot" :class="health === 'ok' ? 'done' : health === 'down' ? 'error' : 'queued'"
                style="margin:0;width:8px;height:8px" />
          <template v-if="health === 'ok'">بک‌اند متصل</template>
          <template v-else-if="health === 'down'">بک‌اند قطع — برای تلاش مجدد کلیک کنید</template>
          <template v-else>اتصال…</template>
        </span>
      </header>
      <main class="main">
        <div class="main-inner">
          <NuxtPage />
        </div>
      </main>
    </div>

    <GlossaryModal v-if="isOpen && activeEntry" :entry="activeEntry" @close="close" @jump="open" />
  </div>
</template>
