import type { GlossaryEntry } from '~/data/types'
import { GLOSSARY_DICTIONARY } from '~/data/glossary'

/** وضعیت سراسری مودال واژه‌نامه — از هر صفحه‌ای با openGlossary('term-id') باز می‌شود */
const isOpen = ref(false)
const activeEntry = ref<GlossaryEntry | null>(null)

export function useGlossary() {
  function open(id: string) {
    const entry = GLOSSARY_DICTIONARY[id]
    if (!entry) return
    activeEntry.value = entry
    isOpen.value = true
  }
  function close() {
    isOpen.value = false
    activeEntry.value = null
  }
  return { isOpen, activeEntry, open, close, dictionary: GLOSSARY_DICTIONARY }
}
