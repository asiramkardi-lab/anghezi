<script setup lang="ts">
/** استودیوی پروپوزال دکتری — پورت‌شده از myTest ProposalStudioTab (عنوان‌ها + MD/LaTeX/BibTeX) */
import { mdProposal, texProposal } from '~/data/proposalText'
import { generateBibtex } from '~/data/quant'

const PROPOSED_TITLES = [
  {
    titleFa: 'برآورد علّی کاربردپذیری آینده توکن‌ها برای مدیریت حافظه محدود KV در مدل‌های زبانی خودبازگشتی',
    titleEn: 'Causal Future-Utility Estimation for Memory-Bounded Language Model Inference in Autoregressive Transformers',
    focus: 'ترکیبی: سیستم و نظریه (پیشنهادی و جامع‌ترین)',
  },
  {
    titleFa: 'سنجش حساسیت توزیع آینده (Future-KL): ساخت اوراکل علّی و تقطیر سیاست‌های تخلیه بلادرنگ کش KV',
    titleEn: 'Future-Distribution Sensitivity Attribution: Constructing Causal Oracles and Distilling Real-Time KV-Cache Eviction Policies',
    focus: 'تفسیرپذیری و یادگیری سیاست (Machine Learning & Interpretability)',
  },
  {
    titleFa: 'مدیریت بهینه حافظه در مدل‌های زبانی با تکیه بر واگرایی آینده و مقاومت در برابر تکه‌تکه‌شدن زیرتوکن‌ها',
    titleEn: 'Robust KV-Cache Retention via Future-Distribution Divergence: Overcoming Subtoken Fragmentation in Multilingual LLMs',
    focus: 'تمرکز بر زبان فارسی و چندزبانه (Cross-Lingual & NLP)',
  },
]

const selected = ref(0)
const view = ref<'md' | 'tex'>('md')
const copied = ref('')
const { open } = useGlossary()

const title = computed(() => PROPOSED_TITLES[selected.value])
const text = computed(() => (view.value === 'md' ? mdProposal(title.value) : texProposal(title.value)))
const bibtex = computed(() => generateBibtex())

async function copy(kind: string, t: string) {
  try { await navigator.clipboard.writeText(t); copied.value = kind; setTimeout(() => (copied.value = ''), 1800) } catch {}
}
function download(t: string, name: string, mime: string) {
  const b = new Blob([t], { type: mime })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(b); a.download = name; a.click(); URL.revokeObjectURL(a.href)
}
</script>

<template>
  <h1>استودیوی تدوین پروپوزال دکتری <span class="ltr muted" style="font-weight:400">(PhD Dissertation Proposal Studio)</span></h1>
  <p class="muted">
    پیش‌نویس کامل پروپوزال با عنوان‌های پیشنهادی، بیان مسئله، پرسش‌های پژوهشی، فرمول‌بندی ریاضی اوراکل Future-KL و چارچوب تجربی —
    خروجی Markdown / LaTeX / BibTeX آمادهٔ دفاع. <b>یادآوری:</b> متن ثابت است؛ برای نسخهٔ خودکارِ مبتنی بر نتایج واقعیِ این بستر،
    <NuxtLink to="/findings">یافته‌ها و پروپوزال</NuxtLink> را ببینید و اعداد دستی عوض نکنید.
  </p>

  <div class="card" style="margin-bottom:16px">
    <h3>عنوان‌های پیشنهادی رساله</h3>
    <div class="flexwrap" style="margin:8px 0">
      <button v-for="(t, i) in PROPOSED_TITLES" :key="i" class="chip" :class="{ on: selected === i }" @click="selected = i">
        عنوان {{ ['الف', 'ب', 'ج'][i] }}
      </button>
    </div>
    <div class="finding">
      <b>{{ title.titleFa }}</b>
      <p class="small muted ltr">{{ title.titleEn }}</p>
      <p class="small" style="color:var(--accent2);margin-top:4px">تمرکز: {{ title.focus }}</p>
    </div>
    <div class="flexwrap" style="margin-top:8px">
      <button class="btn btn-sm" @click="open('future_kl')">مفهوم: Future-KL</button>
      <button class="btn btn-sm" @click="open('intervention_mismatch')">مفهوم: گسست مداخله</button>
      <button class="btn btn-sm" @click="open('causal_utility')">مفهوم: کاربردپذیری علّی</button>
    </div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;flex-wrap:wrap">
      <div class="flexwrap">
        <button class="chip" :class="{ on: view === 'md' }" @click="view = 'md'">Markdown</button>
        <button class="chip" :class="{ on: view === 'tex' }" @click="view = 'tex'">LaTeX</button>
      </div>
      <div class="flexwrap">
        <button class="btn btn-sm" @click="copy('md', mdProposal(title))">{{ copied === 'md' ? '✓' : 'کپی Markdown' }}</button>
        <button class="btn btn-sm" @click="copy('tex', texProposal(title))">{{ copied === 'tex' ? '✓' : 'کپی LaTeX' }}</button>
        <button class="btn btn-sm" @click="copy('bib', bibtex)">{{ copied === 'bib' ? '✓' : 'کپی BibTeX' }}</button>
        <button class="btn btn-2 btn-sm" @click="download(mdProposal(title), 'future-kl-proposal.md', 'text/markdown;charset=utf-8')">⬇ فایل .md</button>
        <button class="btn btn-2 btn-sm" @click="download(texProposal(title), 'future-kl-proposal.tex', 'application/x-tex;charset=utf-8')">⬇ فایل .tex</button>
        <button class="btn btn-2 btn-sm" @click="download(bibtex, 'future-kl-refs.bib', 'text/plain;charset=utf-8')">⬇ فایل .bib</button>
      </div>
    </div>
    <pre class="mono ltr proposalbox">{{ text }}</pre>
  </div>
</template>

<style scoped>
.proposalbox {
  background: rgba(0, 0, 0, 0.3); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px; font-size: 12px; line-height: 1.7; white-space: pre-wrap; word-break: break-word;
  max-height: 70vh; overflow-y: auto; margin-top: 10px;
}
</style>
