import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'
import devApiPlugin from './scripts/dev-api-plugin.mjs'

const backend = `http://127.0.0.1:${process.env.SPELLCONTEXT_BACKEND_PORT ?? '8765'}`

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwind(), mode === 'vercel' && devApiPlugin()],
  publicDir: mode === 'vercel' ? '.vercel-static' : 'public',
  server: {
    host: '127.0.0.1',
    port: mode === 'vercel' ? Number(process.env.PORT ?? 5173) : 5173,
    strictPort: true,
    proxy: mode === 'vercel' ? undefined : Object.fromEntries(
      ['/api', '/docs', '/openapi.json', '/api-docs-assets'].map(path => [path, { target: backend, changeOrigin: true }]),
    ),
  },
  test: { environment: 'jsdom', setupFiles: ['./tests/setup.ts'], include: ['tests/**/*.test.tsx'] },
}))
