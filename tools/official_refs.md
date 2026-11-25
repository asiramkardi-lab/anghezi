# مراجعِ رسمیِ کدِ روش‌ها (آزمونِ هم‌ارزیِ §۲.۳، بازبین ۲۵ نوامبر)

مخزن‌های رسمی که برای نوشتن `tests/test_official_parity.py` (در صف) کلون می‌شوند.
دو نشانیِ قدیمیِ رایج در مقالات جابه‌جا شده‌اند؛ جدولِ درست همین‌جا است:

| روش | مخزنِ رسمیِ کنونی | فایلِ هستۀ امتیاز | وضعیت |
| --- | --- | --- | --- |
| SnapKV | `FasterDecoding/SnapKV` (لیانگ‌زد/اسنپ‌کی‌وی دیگر ۴۰۴ است) | `snapkv/monkeypatch/snapkv_utils.py` (`update_kv`: جمعِ ستونیِ attention روی پنجره، `avg/max_pool1d(kernel=5, pad=2, stride=1)`، topk) | کلون‌شده؛ هم‌ارزیِ ما در `kv_methods/snapkv.py` همین بلوک را با torch-بدیلِ `count_include_pad=True` بازتولید می‌کند |
| H2O | مخزن `tiiuo/llmcache` هم ۴۰۴ است — جایِ تازه در جست‌وجوی GitHub بازیابی شود | — | در صف |
| PyramidKV | `zefan-cai/pyramidkv` (ls-remote سالم؛ کلون در این شبکه یک‌بار نصفه ماند — با `GIT_TERMINAL_PROMPT=0` و لاگ به فایل دوباره امتحان شود) | — | در صف |
| AdaKV / FastGen / DuoAttention | در همان سازمانِ FastGen: `FasterDecoding/*` را بگردید؛ در غیر این صورت از پیوندِ GitHubِ خودِ کاغذها | — | در صف |

راهنمایِ اجرا (شبکه‌دار، خارج از repo — داخلِ repo کلون نکنید):

```bash
mkdir -p /tmp/official_refs && cd /tmp/official_refs
git clone --depth 1 https://github.com/FasterDecoding/SnapKV snapkv
git clone --depth 1 https://github.com/zefan-cai/pyramidkv pyramidkv
```

قراردادِ آزمونِ هم‌ارزی (وقتی نوشته می‌شود):
- فقط با متغیرِ محیطی `FUTUREKL_OFFICIAL_REFS=<path>` اجرا شود (`pytest.mark.skipif`)؛ hashِ commit هر مخزن در سرِآزمون پین شود.
- ورودی: یک `LayerContext` تصادفیِ با دانهٔ ثابت (Q/K واقعیِ پسِ RoPE، same for both sides).
- مقایسه: بردارِ امتیازِ هر هید و سیبِ keep-set؛ تلورانسِ `atol=1e-5, rtol=1e-4` برای fp32.
- اگر کدِ رسمی به مدلِ کامل (monkeypatch) گره خورده بود، همان بلوکِ محاسبه از فایلِ رسمی با `exec`ِ محدودهٔ خطیِ پین‌شده بیرون کشیده شود و خودِ آزمون صراحتاً بنویسد کدام خطوط تطبیق داده می‌شوند — نه بازنویسیِ دست‌نویسِ ما.
