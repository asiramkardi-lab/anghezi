# قالبِ Nuxt Minimal Starter

> **هدفِ سند:** راهنمایِ راه‌اندازی، اجرایِ محیطِ توسعه و ساختِ نسخهٔ production برای فرانت‌اندِ Nuxt 4 پروژهٔ Future-KL (نصبِ وابستگی‌ها، اجرایِ سرورِ توسعه، build و preview).
> **تأییدِ منشأِ داده:** این سند قالبِ رسمیِ Nuxt Minimal Starter است که در پوشهٔ `frontend/` همین مخزن نصب شده است.
> **تاریخِ نسخه:** 2026-11-09

## 1. دامنه و کاربرد این سند

این سند تنها فرانت‌اند (Nuxt) را پوشش می‌دهد. معماریِ کلیِ سامانه، بک‌اندِ FastAPI، مسیرهای API و آدرس‌های سرویس‌ها (`:8001` و `:3001`) در `README.md` توضیح داده شده است. مستنداتِ رسمیِ Nuxt برای آگاهیِ بیشتر در دسترس است: [Nuxt documentation](https://nuxt.com/docs/getting-started/introduction).

## 2. نصبِ وابستگی‌ها

نصبِ وابستگی‌ها الزامی است:

```bash
# npm
npm install

# pnpm
pnpm install

# yarn
yarn install

# bun
bun install
```

## 3. سرورِ توسعه

سرورِ توسعه روی `http://localhost:3000` اجرا می‌شود:

```bash
# npm
npm run dev

# pnpm
pnpm dev

# yarn
yarn dev

# bun
bun run dev
```

## 4. Production

buildِ اپلیکیشن برای production:

```bash
# npm
npm run build

# pnpm
pnpm build

# yarn
yarn build

# bun
bun run build
```

پیش‌نمایشِ موضعیِ buildِ production:

```bash
# npm
npm run preview

# pnpm
pnpm preview

# yarn
yarn preview

# bun
bun run preview
```

## 5. مستنداتِ تکمیلی

برای اطلاعاتِ بیشتر، مستنداتِ استقرار (deployment) در دسترس است: [deployment documentation](https://nuxt.com/docs/getting-started/deployment).
