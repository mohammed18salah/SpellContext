import { copyFile, cp, mkdir, writeFile } from 'node:fs/promises'

const output = new URL('../.vercel/output/', import.meta.url)
const gateway = new URL('functions/api/backend.func/', output)
await mkdir(gateway, { recursive: true })

await Promise.all([
  cp(new URL('../dist/', import.meta.url), new URL('static/', output), { recursive: true }),
  copyFile(new URL('../api/backend.mjs', import.meta.url), new URL('backend.mjs', gateway)),
  copyFile(new URL('../api/http-handler.mjs', import.meta.url), new URL('http-handler.mjs', gateway)),
  writeFile(new URL('.vc-config.json', gateway), JSON.stringify({
    runtime: 'nodejs24.x',
    launcherType: 'Nodejs',
    handler: 'http-handler.mjs',
    maxDuration: 30,
    supportsResponseStreaming: true,
  })),
  writeFile(new URL('config.json', output), JSON.stringify({
    version: 3,
    routes: [{ src: '^/$', dest: '/index.html' }, { handle: 'filesystem' }],
  })),
])
