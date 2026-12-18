import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests/e2e',
  workers: 1,
  timeout: 40_000,
  use: { baseURL: `http://127.0.0.1:${process.env.SPELLCONTEXT_FRONTEND_PORT ?? '5173'}`,
    viewport: { width: 1440, height: 980 }, browserName: 'chromium',
    channel: process.env.SPELLCONTEXT_BROWSER_CHANNEL === 'bundled' ? undefined : process.env.SPELLCONTEXT_BROWSER_CHANNEL ?? 'chrome',
    reducedMotion: 'reduce', screenshot: 'only-on-failure' },
})
