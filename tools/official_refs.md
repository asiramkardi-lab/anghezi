# مراجعِ رسمیِ کدِ روش‌ها (آزمونِ هم‌ارزیِ §۲.۳، بازبین ۲۵ نوامبر)

مخزن‌های رسمی که برای نوشتن `tests/test_official_parity.py` کلون شدند (چهار هم‌ارزیِ نخست سبز است؛ جدولِ درست همین‌جا است — دو نشانیِ قدیمیِ رایج در مقالات جابه‌جا شده‌اند):

| روش | مخزنِ رسمیِ کنونی | فایلِ هستۀ امتیاز | وضعیت |
| --- | --- | --- | --- |
| SnapKV | `FasterDecoding/SnapKV` (لیانگ‌زد/اسنپ‌کی‌وی دیگر ۴۰۴ است) | `snapkv/monkeypatch/snapkv_utils.py` (`update_kv`: جمعِ ستونیِ attention روی پنجره، `avg/max_pool1d(kernel=5, pad=2, stride=1)`، topk) | سبز (۲۵ نوامبر): `tests/test_official_parity.py` همین بلوکِ رسمی را با `exec` بار می‌کند و keep-set ما را می‌سنجد؛ دو حالتِ avg/max هر دو پاس |
| H2O | `FMInference/H2O` (۵۴۲ ستاره، NeurIPS’23 — جایِ رسمیِ تازه؛ `tiiuo/llmcache` قدیمی ۴۰۴ است) | `h2o_hf/utils_lm_eval/modify_llama.py` — بلوکِ «global statistics» در `LlamaAttention_heavy_hitter.forward` (نمونِ ستونیِ softmax روی محورِ پرسش‌ها، topk سراسراسریِ بدونِ استثنایِ تازگی، band موربِ `±recent`) | سبز (۲۵ نوامبر): `test_h2o_parity_official_global_statistics_block` همان بلوک را با نشانگرهایِ پین‌شده بیرون می‌کشد و `exec` می‌کند؛ آزمون صراحتاً می‌پذیرد band رسمی در سطرِ آخر `recent+1`تایی است (موربِ بسته) ولی سازگاریِ harness ما `recent`تایی — تفاوتِ یک‌تاییِ مستند در docstringِ روش |
| PyramidKV | `zefan-cai/pyramidkv` (کلونِ کامل ۲۵ نوامبر، commit 68cd9551) | `pyramidkv/pyramidkv_utils.py` (`PyramidKVCluster.update_kv`: امتیازِ اسنپ‌کی‌وی + جامعۀ بودجۀ هرمیِ `min=span//beta، max=2*span-min، steps=(max-min)//(L-1)`) | سبز (۲۵ نوامبر): `test_pyramidkv_parity_official_cluster` برای لایه‌هایِ ۰/۱۰/۳۱ — بودجۀ هر لایه و سیبِ keep هر هید با cluster رسمی تطبیق داده شد؛ همین آزمون دو انحرافِ ما را گرفت و اصلاح شد: مقسوم‌علیهِ `steps` (باید `L-1`) و بازمرکزی‌کردنِ `max/min` با کسرِ شناور (باید حسابِ دقیقِ کفِ رسمی) — اعدادِ pyramidkv در بستهٔ نهاییِ §۳٫۱ تازه‌سازی می‌شود |
| AdaKV | `FFY0/AdaKV` (commit 04497ab، SHA-256ِ `snapkv_utils.py` = `16ae1064…`) | `adaptive_snapkv/monkeypatch/snapkv_utils.py` (`AdaptiveSnapKVCluster.update_kv`: همان امتیازِ اسنپ‌کی‌وی + سقفِ تطبیقیِ نورم‑entropique روی میانگینِ لایه‌ها + بودجۀ شناورِ هر هید + سیبِ keepِ سراسری) | سبز (۲۵ نوامبر): `test_adakv_parity_official_adaptive_cluster` — کلاسِ رسمی با sys.path بار می‌شود (stubِ بی‌خطرِ `flash_attn` فقط در زمانِ import، هرگز صدا نمی‌شود) و کویوتا و چندگانۀ امتیازِ هر هید مقایسه می‌شود |
| FastGen / DuoAttention | `FasterDecoding/FastGen`؛ DuoAttention در `mit-han-lab/duo-attention` | — | در صف |

راهنمایِ اجرا (شبکه‌دار، خارج از repo — داخلِ repo کلون نکنید):

```bash
mkdir -p /tmp/official_refs && cd /tmp/official_refs
git clone --depth 1 https://github.com/FasterDecoding/SnapKV snapkv
git clone --depth 1 https://github.com/zefan-cai/pyramidkv pyramidkv
```

قراردادِ آزمونِ هم‌ارزی (اجراشده در `tests/test_official_parity.py`):
- فقط با متغیرِ محیطی `FUTUREKL_OFFICIAL_REFS=<path>` اجرا شود (`pytest.mark.skipif`)؛ hashِ commit هر مخزن در سرِآزمون پین شود.
- ورودی: یک `LayerContext` تصادفیِ با دانهٔ ثابت (Q/K واقعیِ پسِ RoPE، same for both sides).
- مقایسه: بردارِ امتیازِ هر هید و سیبِ keep-set؛ تلورانسِ `atol=1e-5, rtol=1e-4` برای fp32.
- **تبصرۀ tie (یافتۀ ۲۵ نوامبر):** `torch.topk` روی امتیازهایِ مساوی رتبه‌بندیِ قطعی ندارد؛ در fp32 دو ستون می‌توانند دقیقاً برابرِ مقدارِ k-ام شوند و official یک شاخص را بردارد و ما دیگری. پس آزمون برابرِ دقیقِ سیب را فقط وقتی می‌خواهد که هیچ ابهامی در مرزِ cut نباشد (`cut_ambiguous`)؛ وگرنه برابریِ چندگانهٔ امتیازها (score multiset) را با `allclose(atol=1e-9)` می‌سنجد. این یک باگِ ما نبود، ذاتِ topk است.
- اگر کدِ رسمی به مدلِ کامل (monkeypatch) گره خورده بود، همان بلوکِ محاسبه از فایلِ رسمی با `exec`ِ محدودهٔ خطیِ پین‌شده بیرون کشیده شود و خودِ آزمون صراحتاً بنویسد کدام خطوط تطبیق داده می‌شوند — نه بازنویسیِ دست‌نویسِ ما.
