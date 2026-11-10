export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',
  ssr: false, // local research tool: SPA keeps EventSource/state simple
  modules: ['@nuxt/ui'],
  css: ['~/assets/css/main.css'],
  runtimeConfig: { public: { apiBase: 'http://localhost:8001' } }, // override: NUXT_PUBLIC_API_BASE
  app: { head: { htmlAttrs: { lang: 'fa', dir: 'rtl' }, title: 'Future-KL' } },
  devtools: { enabled: false },
})
