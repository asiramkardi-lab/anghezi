export function explainError(e: any): string {
  const status = e?.response?.status ?? e?.statusCode
  const detail = e?.data?.detail
  if (!status) return 'اتصال به سرور برقرار نشد. مطمئن شوید بک‌اند اجرا است (پیش‌فرض: پورت ۸۰۰۱).'
  if (status === 422 && Array.isArray(detail))
    return detail.map((d: any) => `${(d.loc || []).slice(1).join('.') || 'ورودی'}: ${d.msg}`).join('؛ ')
  if (status === 429) return 'صف پر است؛ کمی بعد دوباره تلاش کنید.'
  return typeof detail === 'string' ? detail : `خطای سرور (${status})`
}
export function useApi() {
  const base = useRuntimeConfig().public.apiBase as string
  async function call<T>(path: string, opts: any = {}): Promise<T> {
    try { return await $fetch<T>(base + path, opts) } catch (e: any) { throw new Error(explainError(e)) }
  }
  return { base, call }
}
