<script setup lang="ts">
/** پورت‌شده از myTest/src/components/DeepInsightsTab.tsx — تحلیل‌های روش‌شناختی ثابت */
const openInspector = ref<string>('q1')
const { open } = useGlossary()
</script>

<template>
  <h1>تحلیل‌های عمیق روش‌شناختی: حل پارادوکس اوراکل و چالش زبان فارسی</h1>
  <p class="muted">
    این بخش به سه پرسش اساسی در پروپوزال دکتری پاسخ می‌دهد: (۱) چرا در گزارش اولیه به اشتباه تصور شد Idea6 از Random بدتر است و چگونه نظریه گسست مداخله این تناقض را حل کرد؟ (۲) چرا الگوریتم‌های رایج مقالات (H2O, SnapKV) روی زبان فارسی دچار شکست می‌شوند؟ و (۳) هر یک از سه معیار KL، ΔNLL و Evidence Recall دقیقاً چه چیزی را می‌سنجند.
  </p>

  <!-- Insight 1 -->
  <div class="card" style="margin-bottom:16px">
    <h3>۱. نظریه گسست معناشناسی مداخله <span class="ltr muted" style="font-weight:400">(The Intervention Mismatch Theorem)</span></h3>
    <p class="small muted">حل تناقض ظاهری: یافته F4a در برابر F4b و اثبات F2 — برای جزئیات روی هر کارت کلیک کنید.</p>

    <div class="grid cols-2" style="margin-top:10px">
      <!-- Card A: Remove -->
      <div class="card" style="border-color:rgba(244,63,94,.4);cursor:pointer" @click="openInspector = openInspector === 'q1' ? '' : 'q1'">
        <div class="row" style="justify-content:space-between">
          <b style="color:#fda4af">● مداخله حذف فیزیکی (Prompt Deletion / Remove)</b>
          <span class="pill ltr">P \ {t_i}</span>
        </div>
        <p class="small" style="margin-top:8px">
          توکن از ابتدای پردازش وجود ندارد. تمام توکن‌های بعد از آن هرگز اطلاعات i را ندیده‌اند. بنابراین نمایش مخفی (Hidden States) تمام لایه‌ها تغییر می‌کند.
        </p>
        <div class="mono small ltr" style="background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:8px;padding:8px;margin-top:8px">
          <div class="muted">نتیجه آزمون Sanity درون‌مداخله‌ای (F4a):</div>
          <div style="color:var(--good);font-weight:700">Top (+1.652) ≫ Random (+0.473) ≫ Bottom (+0.008)</div>
          <div class="muted">p &lt; 0.0001 (Wilcoxon paired) — کاملاً معتبر درون تعریف خودش!</div>
        </div>
        <div v-show="openInspector === 'q1'" class="small" style="margin-top:8px;border-top:1px dashed var(--border);padding-top:8px">
          <b>چرا این «درست» ولی «ناکارآمد» است؟</b> اوراکل حذف فیزیکی یک تعریفِ خودش‌بسته (self-consistent) از اهمیت می‌سازد: رتبه‌بندی داخل همین تعریف کاملاً معنادار است (Top ≫ Random ≫ Bottom)، اما هیچ تضمینی ندارد که همین رتبه‌بندی برای عملیات واقعیِ تخلیهٔ کش هم منتقل شود — چون آن عملیات، بردارهای پنهان را دست‌نخورده می‌گذارد. با <NuxtLink to="/verify">تأیید (Verification)</NuxtLink> و <NuxtLink to="/oracle">اوراکل ایده ۶</NuxtLink> خودتان بازتولیدش کنید.
        </div>
      </div>

      <!-- Card B: Evict -->
      <div class="card" style="border-color:rgba(34,211,238,.35);cursor:pointer" @click="openInspector = openInspector === 'q2' ? '' : 'q2'">
        <div class="row" style="justify-content:space-between">
          <b style="color:#67e8f9">● مداخله تخلیه کش (KV-Cache Eviction / Evict)</b>
          <span class="pill ltr">KV Cache Mask</span>
        </div>
        <p class="small" style="margin-top:8px">
          مدل ابتدا کل پرامپت را می‌بیند و K/V توکن‌ها را می‌سازد؛ سپس فقط ستون K/V توکن i در کش صفر می‌شود. اطلاعات i هنوز در بردار پنهان توکن‌های بعدی باقی مانده است!
        </p>
        <div class="mono small ltr" style="background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:8px;padding:8px;margin-top:8px">
          <div class="muted">نتیجه ارزیابی در موتور KV (یافته F2):</div>
          <div style="color:var(--good);font-weight:700">Future-KL: 2.36 (ایده ما) vs 8.49 (Random)</div>
          <div style="color:var(--good)">Evidence Recall: 73.2% vs 19.8% — برتری مطلق بر خطوط پایه!</div>
        </div>
        <div v-show="openInspector === 'q2'" class="small" style="margin-top:8px;border-top:1px dashed var(--border);padding-top:8px">
          <b>نکتهٔ کلیدی:</b> اعداد بالا ارجاع‌های ادبی/نمونه‌اند؛ عددِ واقعیِ همین بستر را از <NuxtLink to="/benchmark">محکزنی روش‌ها</NuxtLink> و <NuxtLink to="/results">نتایج</NuxtLink> بخوانید — آن‌ها از logits واقعی مدل روی دادهٔ واقعی اندازه‌گیری می‌شوند.
        </div>
      </div>
    </div>

    <div class="alert" style="margin-top:12px">
      <b style="color:var(--accent)">✦ اصل دوم منشور پژوهش (Constitution Principle II):</b>
      <p class="small" style="margin-top:4px">
        اهمیت، یک ویژگی <i>وابسته به مداخله</i> است، نه یک صفت ذاتیِ مدل. همبستگی اسپیرمن بین رتبه‌بندیِ remove و evict تنها <span class="mono ltr">ρ = 0.012</span> است — یعنی دو تعریف «مهم» تقریباً هیچ اشتراکی ندارند (<span class="mono">۱۳.۹٪</span> همپوشانی مجموعهٔ Top).
      </p>
      <div class="flexwrap" style="margin-top:6px">
        <button class="btn btn-sm" @click="open('future_kl')">مفهوم: Future-KL</button>
        <button class="btn btn-sm" @click="open('intervention_mismatch')">مفهوم: گسست مداخله</button>
      </div>
    </div>
  </div>

  <!-- Insight 2 -->
  <div class="card" style="margin-bottom:16px">
    <h3>۲. معمای زبان فارسی: چرا H2O و SnapKV در زبان‌های پربار <span class="ltr muted" style="font-weight:400">(High-Fertility)</span> می‌شکنند؟</h3>
    <p class="small muted">چرا توجه در زبان‌های غیرلاتین پراکنده می‌شود و چگونه Future-KL آن را حل می‌کند؟</p>

    <div class="grid cols-2" style="margin-top:10px">
      <div class="card">
        <div class="row" style="justify-content:space-between">
          <b class="ltr">انگلیسی (Fertility ≈ 1.3)</b>
          <span class="pill" style="color:var(--good)">توکن‌های یکپارچه</span>
        </div>
        <div class="mono small ltr" style="background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:8px;padding:8px;margin:8px 0">
          Word: <span style="color:#f59e0b">"university"</span> → 1 token: <span style="color:var(--good)">[university]</span>
        </div>
        <p class="small">
          در انگلیسی، مفهوم کلمه در یک یا دو توکن متمرکز است. روش‌های هیوریستیک مثل H2O به راحتی وزن بالای توجه این یک توکن را شناسایی می‌کنند و آن را نگه می‌دارند.
        </p>
      </div>
      <div class="card">
        <div class="row" style="justify-content:space-between">
          <b class="ltr">فارسی (Fertility ≈ 3.5 – 6.0)</b>
          <span class="pill" style="color:var(--bad)">خردشدن به بایت‌توکن</span>
        </div>
        <div class="mono small" style="background:rgba(0,0,0,.25);border:1px solid var(--border);border-radius:8px;padding:8px;margin:8px 0">
          کلمه: <span style="color:#f59e0b">"پیش‌بینی‌ناپذیری"</span> → ۵ توکن: <span style="color:var(--bad)">[پیش, بینی, ‌, نا, پذیری]</span>
        </div>
        <p class="small">
          وزن توجه بین ۵ قطعه تقسیم می‌شود؛ بنابراین هیچ قطعه‌ای به حد نصاب «Heavy Hitter» روش H2O نمی‌رسد و همهٔ قطعه‌های کلمه از کش تخلیه می‌شوند — شکست معنایی کامل، بدون اینکه هیچ‌کدام از توکن‌ها «مهمِ منفرد» به نظر برسند.
        </p>
      </div>
    </div>

    <div class="alert" style="margin-top:12px">
      <b style="color:var(--accent2)">؟ چرا ایده Future-KL در برابر این مشکل مقاوم است؟</b>
      <p class="small" style="margin-top:4px">
        روش Future-KL به وزن توجه گذشته نگاه نمی‌کند؛ بلکه بررسی می‌کند که اگر این قطعه حذف شود، آیا خروجی ۱۰۰ توکن آینده تغییر می‌کند یا خیر؟ چون حذف حتی یک تکه از کلمهٔ فارسی، توزیع آیندهٔ مرتبط با آن مفهوم را مختل می‌کند، قطعه‌های یک کلمه به‌صورت گروهی شناسایی و حفظ می‌شوند — مستقل از پراکندگی وزن توجه. این را می‌توانید روی مدل‌های واقعی با فروکش‌های مختلف باروری زیرتوکن در <NuxtLink to="/stress">آزمون مقاومت</NuxtLink> و <NuxtLink to="/features">وضعیت State</NuxtLink> ببینید.
      </p>
      <div class="flexwrap" style="margin-top:6px">
        <button class="btn btn-sm" @click="open('subtoken_fertility')">مفهوم: باروری زیرتوکن</button>
        <button class="btn btn-sm" @click="open('heavy_hitters')">مفهوم: Heavy Hitters</button>
      </div>
    </div>
  </div>

  <!-- Insight 3 -->
  <div class="card">
    <h3>۳. کالبدشکافی معیارها: <span class="ltr muted" style="font-weight:400">KL vs ΔNLL vs Evidence Recall</span></h3>
    <p class="small muted">پارادوکس خلاصه‌نویس در برابر واقعیت مشخص — The Representative Summary vs Specific Fact trade-off</p>
    <div class="grid cols-3" style="margin-top:10px">
      <div class="card">
        <b class="mono ltr" style="color:var(--accent)">1. Future-KL (واگرایی توزیع)</b>
        <p class="small" style="margin-top:6px">
          <span class="mono ltr">D_KL(p(·|P) ‖ p(·|P∖{t_i}))</span> — چقدر کل توزیع احتمالِ آینده جابه‌جا می‌شود؟ حساس به «هر تغییری»، حتی اگر پاسخ مرجع عوض نشود. معیار مرجع اوراکل ما.
        </p>
        <button class="btn btn-sm" style="margin-top:6px" @click="open('future_kl')">جزئیات واژه‌نامه</button>
      </div>
      <div class="card">
        <b class="mono ltr" style="color:#f59e0b">2. ΔNLL (آسیب به پاسخ مرجع)</b>
        <p class="small" style="margin-top:6px">
          فقط فاصلهٔ پاسخِ <i>مرجعِ مشخص</i> را می‌سنجد: اگر توکن حذف‌شده صرفاً لحن یا خلاصهٔ جایگزین را عوض کند، ΔNLL تقریباً صفر است. خطوط پایهٔ هیوریستیک روی همین معیار «خوب» به نظر می‌رسند در حالی که حقیقت را گم کرده‌اند.
        </p>
        <button class="btn btn-sm" style="margin-top:6px" @click="open('delta_nll')">جزئیات واژه‌نامه</button>
      </div>
      <div class="card">
        <b class="mono ltr" style="color:var(--good)">3. Evidence Recall (پوشش شاهد)</b>
        <p class="small" style="margin-top:6px">
          آیا توکن‌های حاوی شاهد (عدد، نام، فکت) که پاسخ نهایی به آن‌ها تکیه دارد، هنوز در کش هستند؟ پارادوکس: یک سیاست می‌تواند ΔNLL عالی و Evidence Recall فاجعه‌بار داشته باشد — پس هر سه معیار را با هم بخوانید (<NuxtLink to="/benchmark">بنچمارک</NuxtLink>).
        </p>
        <button class="btn btn-sm" style="margin-top:6px" @click="open('needle_in_a_haystack')">جزئیات واژه‌نامه</button>
      </div>
    </div>
  </div>
</template>
