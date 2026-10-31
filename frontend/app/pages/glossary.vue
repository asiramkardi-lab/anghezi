<script setup lang="ts">
import type { GlossaryEntry } from '~/data/types'

const { open, dictionary } = useGlossary()
const search = ref('')
const cat = ref('all')

const all = computed<GlossaryEntry[]>(() => Object.values(dictionary))
const cats = computed(() => {
  const set = new Map<string, string>()
  for (const e of all.value) set.set(e.category, e.categoryLabelFa)
  return [...set.entries()]
})
const shown = computed(() =>
  all.value.filter((e) => {
    if (cat.value !== 'all' && e.category !== cat.value) return false
    if (!search.value) return true
    const q = search.value.toLowerCase()
    return e.termFa.includes(search.value) || e.termEn.toLowerCase().includes(q) || e.simpleExplanationFa.includes(search.value)
  }),
)
</script>

<template>
  <h1>واژه‌نامهٔ تعاملی (Glossary)</h1>
  <p class="muted">
    تمام اصطلاحات کلیدی پژوهش Future-KL با توضیح ساده، جزئیات فنی، مثال عینی و نقش هر مفهوم در رساله.
    این واژه‌نامه در سراسر اپ به‌صورت تولتیپ نیز در دسترس است — روی هر مفهوم در صفحات دیگر می‌توانید کلیک کنید.
  </p>

  <div class="row" style="margin-bottom:14px">
    <div class="field" style="margin:0"><input v-model="search" placeholder="جستجو… (فارسی یا انگلیسی)" style="width:260px"></div>
    <div class="flexwrap">
      <button class="chip" :class="{ on: cat === 'all' }" @click="cat = 'all'">همه ({{ all.length }})</button>
      <button v-for="[k, label] in cats" :key="k" class="chip" :class="{ on: cat === k }" @click="cat = k">
        {{ label }} ({{ all.filter((e) => e.category === k).length }})
      </button>
    </div>
  </div>

  <div class="grid cols-2">
    <div v-for="e in shown" :key="e.id" class="card" style="cursor:pointer" @click="open(e.id)">
      <div class="row" style="justify-content:space-between">
        <b>{{ e.termFa }}</b>
        <span class="pill">{{ e.categoryLabelFa }}</span>
      </div>
      <div class="small muted ltr">{{ e.termEn }}</div>
      <p class="small" style="margin-top:6px">{{ e.simpleExplanationFa }}</p>
      <p v-if="e.formulaOrSyntax" class="mono small ltr" style="color:var(--accent2);margin-top:4px">{{ e.formulaOrSyntax }}</p>
    </div>
  </div>
  <p v-if="!shown.length" class="muted">موردی یافت نشد.</p>
</template>
