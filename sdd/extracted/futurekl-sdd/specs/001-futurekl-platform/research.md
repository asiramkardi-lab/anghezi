# Research & Decisions
| تصمیم | دلیل | بدیل‌ها |
|---|---|---|
| batch بدون padding | حذف یک token ⇒ طول ثابت L−1 | padding+mask (خطا‌پذیر) |
| `logits_to_keep` (یا `num_logits_to_keep`) با fallback به slice | کاهش حافظه از N×V به m×V | slice بعد از forward (حافظهٔ زیاد) |
| `position_ids` صریح | حفظ RoPE اصلی در remove | بازشماره‌گذاری (اثر ساختگی، مستند‌شده در گزارش‌ها) |
| mask با `DynamicCache.batch_repeat_interleave` + deepcopy | معناشناسی evict دقیق | ساخت cache از صفر برای هر i (کندتر) |
| SQLite | ساده، پایدار، بدون سرویس | JSON فایل (race)، Postgres (اضافه) |
| SSE | ساده، auto-reconnect | WebSocket |
| Wilcoxon یک‌طرفه `greater`, `zero_method=wilcox` | با p=.031 برای n=5 در گزارش‌ها سازگار | دوطرفه (کمینهٔ p=.0625 در n=5) |
| Nuxt `ssr:false` | ابزار محلی؛ ساده‌سازی EventSource | SSR (سود ندارد) |
| @nuxt/ui | RTL، تیره، دسترس‌پذیر، سریع | ساخت کامپوننت از صفر |
**بهینه‌سازی آتی**: برای حذف token i فقط پسوند [i,N) تغییر می‌کند؛ KV پیشوند قابل بازاستفاده است (هزینه O(N−i) به‌جای O(N)). نیازمند padding چپ؛ فقط با تست برابری عددی فعال شود.
**ریسک‌ها**: تفاوت نسخهٔ transformers در امضای cache/logits_to_keep ⇒ تست سازگاری؛ مدل‌های multimodal (Gemma3) باید از مسیر متن‌-فقط لود شوند.
