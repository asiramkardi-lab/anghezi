export const STATUS: Record<string, { label: string; color: 'neutral' | 'info' | 'success' | 'error' | 'warning' }> = {
  queued: { label: 'در صف', color: 'neutral' }, running: { label: 'در حال اجرا', color: 'info' },
  succeeded: { label: 'موفق', color: 'success' }, failed: { label: 'ناموفق', color: 'error' },
  cancelled: { label: 'لغو شد', color: 'warning' }, interrupted: { label: 'قطع شد (ری‌استارت)', color: 'warning' },
}
export const TERMINAL = ['succeeded', 'failed', 'cancelled', 'interrupted']

export const VERDICTS: Record<string, { title: string; color: 'success' | 'warning' | 'error' | 'neutral'; icon: string; text: string }> = {
  strong: { title: 'قوی ✓', color: 'success', icon: 'i-lucide-circle-check',
    text: 'حذف token‌هایی که معیار «مهم» دانسته، به‌طور معنادار بیش از حذف تصادفی به مدل آسیب زد. معیار در این آزمون کار می‌کند.' },
  weak: { title: 'ضعیف', color: 'warning', icon: 'i-lucide-circle-alert',
    text: 'جهت درست است (مهم‌ها بیشتر آسیب زدند) اما اختلاف کم است یا از نظر آماری قطعی نیست. با آیتم‌های بیشتر یا prompt بلندتر دوباره بسنجید.' },
  inverted: { title: 'معکوس', color: 'error', icon: 'i-lucide-circle-x',
    text: 'حذف تصادفی به‌طور معنادار بیش از حذف «مهم‌ها» آسیب زد. تنظیمات (معناشناسی، طول، ادامهٔ مرجع) را بازبینی کنید.' },
  no_signal: { title: 'بدون سیگنال', color: 'neutral', icon: 'i-lucide-minus-circle',
    text: 'تفاوت قابل‌اتکایی دیده نشد. اگر prompt‌ها کوتاه‌اند ممکن است آسیب «اشباع» شده باشد: هر حذفی همان‌قدر خراب می‌کند.' },
  insufficient: { title: 'داده کافی نیست', color: 'neutral', icon: 'i-lucide-database',
    text: 'حداقل ۵ آیتم معتبر لازم است؛ با کمتر از آن آزمون آماری نمی‌تواند به سطح معناداری برسد.' },
}
export const GLOSSARY: Record<string, string> = {
  token: 'کوچک‌ترین واحد ورودی مدل (تکه‌ای از واژه).',
  oracle: 'رتبه‌بندی مرجع اهمیت token‌ها که با حذف واقعی آن‌ها از مدل به دست می‌آید.',
  dnll: 'افزایش خطای مدل پس از حذف؛ بزرگ‌تر یعنی آسیب بیشتر. فقط مقایسهٔ نسبی معتبر است.',
  p: 'احتمال اینکه تفاوت تصادفی باشد؛ کمتر از ۰٫۰۵ یعنی تفاوت قابل‌اتکا است.',
  sink: 'چهار token نخست که همیشه حفظ می‌شوند (مدل‌ها ساختاری به آن‌ها توجه می‌کنند).',
  m_eff: 'تعداد مرحله‌های ادامه‌ای که واقعاً امتیازدهی شد (اگر تولید زودتر تمام شود کمتر از m است).',
  semantics: 'روش حذف: remove=حذف فیزیکی با حفظ position، mask=پنهان‌کردن از KV cache، zero=صفرکردن بردار.',
}
export const f = (v: number | null | undefined, d = 3) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d))
