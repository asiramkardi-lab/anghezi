import { useApi } from './useApi'

/** Submit an async job to the FastAPI backend and poll until done/error. */
export const useJob = () => {
  const { post, get } = useApi()

  async function run<T = any>(path: string, payload: any = {}): Promise<{ result: T, job: any }> {
    const { job_id } = await post(path, payload)
    for (;;) {
      await new Promise((r) => setTimeout(r, 1400))
      const j: any = await get(`/api/jobs/${job_id}`)
      if (j.status === 'done') return { result: j.result as T, job: j }
      if (j.status === 'error') throw new Error(j.error || 'job failed')
    }
  }

  return { run }
}
