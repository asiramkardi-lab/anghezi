<script setup lang="ts">
import type { GlossaryEntry } from '~/data/types'

defineProps<{ entry: GlossaryEntry }>()
const emit = defineEmits<{ (e: 'close'): void; (e: 'jump', id: string): void }>()

const { dictionary } = useGlossary()
const catColor: Record<string, string> = {
  phd_core: 'var(--accent)', memory: 'var(--accent2)', architecture: '#a3e635',
  metrics: '#f59e0b', information_theory: '#f472b6',
}
</script>

<template>
  <div class="gmodal-backdrop" @click.self="emit('close')">
    <div class="gmodal">
      <div class="gmodal-head">
        <span class="pill" :style="{ borderColor: catColor[entry.category] || 'var(--border)', color: catColor[entry.category] || undefined }">
          {{ entry.categoryLabelFa }}
        </span>
        <h3 style="margin:6px 0 2px">{{ entry.termFa }} <span class="muted ltr" style="font-weight:400">({{ entry.termEn }})</span></h3>
        <p v-if="entry.pronunciation" class="small muted ltr">{{ entry.pronunciation }}</p>
        <button class="btn btn-sm gmodal-x" @click="emit('close')">✕</button>
      </div>
      <div class="gmodal-body">
        <div class="finding"><b class="small">به زبان ساده</b><p class="small">{{ entry.simpleExplanationFa }}</p></div>
        <div class="finding"><b class="small">جزئیات فنی</b><p class="small">{{ entry.technicalDetailsFa }}</p></div>
        <div v-if="entry.formulaOrSyntax" class="finding"><b class="small">فرمول / نماد</b><p class="mono small ltr">{{ entry.formulaOrSyntax }}</p></div>
        <div class="finding"><b class="small">مثال عینی</b><p class="small">{{ entry.concreteExampleFa }}</p></div>
        <div v-if="entry.futureKlRoleFa" class="finding"><b class="small" style="color:var(--accent)">نقش در Future-KL</b><p class="small">{{ entry.futureKlRoleFa }}</p></div>
        <div v-if="entry.relatedTerms?.length" class="flexwrap" style="margin-top:8px">
          <button
            v-for="r in entry.relatedTerms" :key="r"
            class="btn btn-sm" :disabled="!dictionary[r]"
            @click="emit('jump', r)"
          >{{ dictionary[r]?.termFa || r }}</button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.gmodal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.6);
  display: flex; align-items: center; justify-content: center; z-index: 90; padding: 16px;
}
.gmodal {
  background: var(--card); border: 1px solid var(--border); border-radius: 14px;
  width: min(680px, 100%); max-height: 85vh; display: flex; flex-direction: column;
}
.gmodal-head { position: relative; padding: 16px 18px 10px; border-bottom: 1px solid var(--border); }
.gmodal-x { position: absolute; top: 12px; left: 12px; }
.gmodal-body { padding: 12px 18px 18px; overflow-y: auto; }
</style>
