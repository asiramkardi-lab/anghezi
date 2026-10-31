export const useApi = () => {
  const config = useRuntimeConfig()
  const base = (config.public?.apiBase as string) || 'http://172.16.22.61:8001'

  async function json<T = any>(path: string, opts: RequestInit = {}): Promise<T> {
    const r = await fetch(`${base}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
    })
    if (!r.ok) {
      let msg = `${r.status} ${r.statusText}`
      try { const b = await r.json(); msg = (b.detail as string) || msg; } catch {}
      throw new Error(msg)
    }
    return r.json()
  }

  return { base, json, get: (p: string) => json(p), post: (p: string, body: any) => json(p, { method: 'POST', body: JSON.stringify(body) }) }
}

export const fmt = (n: number | null | undefined, d = 4) => (n == null ? '—' : Number(n).toFixed(d))
