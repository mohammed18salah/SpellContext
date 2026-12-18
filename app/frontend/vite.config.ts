import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

const backend = `http://127.0.0.1:${process.env.SPELLCONTEXT_BACKEND_PORT ?? '8765'}`

export default defineConfig({
  plugins: [react(), tailwind()],
  server: {
    host: '127.0.0.1', port: 5173, strictPort: true,
    proxy: Object.fromEntries(['/api', '/docs', '/openapi.json', '/api-docs-assets'].map(path => [path, { target: backend, changeOrigin: true }])),
  },
  test: { environment: 'jsdom', setupFiles: ['./tests/setup.ts'], include: ['tests/**/*.test.tsx'] },
})
