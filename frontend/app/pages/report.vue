<script setup lang="ts">
/* صفحهٔ «گزارشِ یکپارچۀ آزمایش‌ها»: فایل EXPERIMENTS_REPORT.md را زنده از بک‌اند
   می‌خواند و با یک رندرگر کوچکِ Markdown (هدر، جدول، لیست، نقل‌قول، بولد) نمایش می‌دهد. */
const { base } = useApi()
const md = ref('')
const err = ref('')
const copied = ref(false)

async function load() {
  err.value = ''
  try {
    const r = await fetch(`${base}/api/experiments-report`)
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    md.value = await r.text()
  } catch (e: any) { err.value = e.message || String(e) }
}
onMounted(load)

function esc(s: string) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}
function inline(s: string) {
  return esc(s)
    .replace(/\$\$([^$]+)\$\$/g, '<em>$1</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
}
function render(src: string): string {
  const lines = src.split(/\r?\n/)
  const out: string[] = []
  let i = 0
  while (i < lines.length) {
    const ln = lines[i]
    if (/^\s*$/.test(ln)) { i++; continue }
    if (/^---+\s*$/.test(ln)) { out.push('<hr>'); i++; continue }
    const h = ln.match(/^(#{1,4})\s+(.*)$/)
    if (h) { const n = h[1].length; out.push(`<h${n}>${inline(h[2])}</h${n}>`); i++; continue }
    if (/^>\s?/.test(ln)) {
      const buf: string[] = []
      while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, '')); i++ }
      out.push(`<blockquote>${buf.map(inline).join('<br>')}</blockquote>`); continue
    }
    if (/^\|/.test(ln) && i + 1 < lines.length && /^\|[\s\-|:]+\|/.test(lines[i + 1])) {
      const rows: string[][] = []
      while (i < lines.length && /^\|/.test(lines[i])) {
        if (!/^\|[\s\-|:]+\|/.test(lines[i])) {
          rows.push(lines[i].split('|').slice(1, -1).map((c) => c.trim()))
        }
        i++
      }
      const head = rows.shift() || []
      const body = rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')
      out.push(`<table><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table>`)
      continue
    }
    if (/^\s*(\d+)[.)]\s+/.test(ln)) {
      const items: string[] = []
      while (i < lines.length && /^\s*(\d+)[.)]\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*\d+[.)]\s+/, '')); i++ }
      out.push(`<ol>${items.map((t) => `<li>${inline(t)}</li>`).join('')}</ol>`); continue
    }
    if (/^\s*[-*]\s+/.test(ln)) {
      const items: string[] = []
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { items.push(lines[i].replace(/^\s*[-*]\s+/, '')); i++ }
      out.push(`<ul>${items.map((t) => `<li>${inline(t)}</li>`).join('')}</ul>`); continue
    }
    const p: string[] = [ln]
    while (i < lines.length && lines[i].trim() && !/^(#|>|\||---|\s*[-*]\s|\s*\d+[.)]\s)/.test(lines[i])) { p.push(lines[i]); i++ }
    out.push(`<p>${p.map(inline).join(' ')}</p>`)
  }
  return out.join('\n')
}
const html = computed(() => (md.value ? render(md.value) : ''))

async function copyText() {
  try { await navigator.clipboard.writeText(md.value); copied.value = true; setTimeout(() => (copied.value = false), 1500) } catch {}
}
function download() {
  const b = new Blob([md.value], { type: 'text/markdown;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(b); a.download = 'EXPERIMENTS_REPORT.md'; a.click()
  URL.revokeObjectURL(a.href)
}
</script>

<template>
  <div>
    <div class="row" style="justify-content:space-between">
      <h1>گزارشِ یکپارچۀ آزمایش‌ها</h1>
      <div class="row" style="gap:8px">
        <button class="sm" @click="load">تازه‌سازی</button>
        <button class="sm" :disabled="!md" @click="copyText">{{ copied ? '✔ کپی شد' : 'کپی Markdown' }}</button>
        <button class="sm" :disabled="!md" @click="download">⬇ دانلود .md</button>
      </div>
    </div>
    <p class="muted small">
      این صفحه فایل <code>EXPERIMENTS_REPORT.md</code> را زنده از مخزن می‌خواند: نتایجِ همۀ آزمایش‌ها
      (ماتریسِ ۲۵ روش، سلامت، پایداریِ Y، بین‌مدلی، remove/evict و مشاغلِ رابطِ کاربری) در یک گزارش.
    </p>
    <div v-if="err" class="errorbox" style="margin-bottom:16px">{{ err }}</div>
    <div v-if="md" class="card md" v-html="html" />
    <p v-else-if="!err" class="muted">در حالِ بارگذاری…</p>
  </div>
</template>

<style scoped>
.md :deep(h1) { font-size: 22px; margin: 6px 0 14px; }
.md :deep(h2) { font-size: 18px; margin: 22px 0 10px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
.md :deep(h3) { font-size: 15px; margin: 16px 0 8px; }
.md :deep(p) { line-height: 1.9; margin: 8px 0; }
.md :deep(blockquote) {
  margin: 10px 0; padding: 10px 14px; border-inline-start: 3px solid var(--accent, #7d6bff);
  background: var(--bg2); border-radius: 8px; line-height: 1.9;
}
.md :deep(table) { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 13px; }
.md :deep(th), .md :deep(td) { border: 1px solid var(--border); padding: 6px 9px; text-align: right; }
.md :deep(th) { background: var(--bg2); }
.md :deep(code) { background: var(--bg2); padding: 1px 5px; border-radius: 5px; font-size: 12px; }
.md :deep(ol), .md :deep(ul) { padding-inline-start: 22px; line-height: 1.9; margin: 8px 0; }
.md :deep(hr) { border: none; border-top: 1px solid var(--border); margin: 18px 0; }
.md :deep(b) { color: var(--text); }
</style>
