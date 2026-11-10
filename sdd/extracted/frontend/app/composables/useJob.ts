export interface Job {
  id: string; kind: string; params: any; status: string; done: number; total: number; message: string
  result: any | null; error: string | null; created_at: number; started_at?: number; finished_at?: number; reused?: boolean
}
/** Submit + follow a job: SSE with automatic polling fallback; cleans up on unmount. */
export function useJob() {
  const { base, call } = useApi()
  const job = ref<Job | null>(null)
  const error = ref<string | null>(null)
  const progress = reactive({ done: 0, total: 0, message: '' })
  let es: EventSource | null = null
  let timer: ReturnType<typeof setInterval> | null = null
  const active = computed(() => !!job.value && !TERMINAL.includes(job.value.status))
  const pct = computed(() => (progress.total ? Math.round((progress.done / progress.total) * 100) : null))

  function stop() { es?.close(); es = null; if (timer) clearInterval(timer); timer = null }
  async function refresh(id: string) {
    const j = await call<Job>(`/api/v1/jobs/${id}`)
    job.value = j; progress.done = j.done; progress.total = j.total; progress.message = j.message || ''
  }
  function poll(id: string) {
    if (timer) return
    timer = setInterval(async () => {
      try { await refresh(id); if (!active.value) stop() } catch (e: any) { error.value = e.message; stop() }
    }, 1500)
  }
  function follow(id: string) {
    stop()
    if (typeof EventSource === 'undefined') return poll(id)
    es = new EventSource(`${base}/api/v1/jobs/${id}/events`)
    es.addEventListener('status', (e: any) => { job.value = { ...(job.value as Job), ...JSON.parse(e.data) } })
    es.addEventListener('progress', (e: any) => Object.assign(progress, JSON.parse(e.data)))
    es.addEventListener('done', async () => { stop(); try { await refresh(id) } catch (e: any) { error.value = e.message } })
    es.onerror = () => { es?.close(); es = null; poll(id) } // network hiccup => fall back to polling
  }
  async function load(id: string) {
    try { await refresh(id); if (active.value) follow(id) } catch (e: any) { error.value = e.message }
  }
  async function submit(kind: string, params: any, force = false) {
    error.value = null; job.value = null; Object.assign(progress, { done: 0, total: 0, message: '' })
    try {
      const j = await call<Job>('/api/v1/jobs', { method: 'POST', body: { kind, params, force } })
      job.value = j
      if (!TERMINAL.includes(j.status)) follow(j.id)
      return j
    } catch (e: any) { error.value = e.message }
  }
  async function cancel() {
    if (job.value) await call(`/api/v1/jobs/${job.value.id}`, { method: 'DELETE' }).catch((e: any) => (error.value = e.message))
  }
  onScopeDispose(stop)
  return { job, error, progress, pct, active, submit, load, cancel }
}
