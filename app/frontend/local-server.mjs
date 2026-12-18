import { existsSync } from 'node:fs'
import { createServer } from 'vite'

const server = await createServer({ server: { port: Number(process.env.SPELLCONTEXT_FRONTEND_PORT ?? 5173) } })
await server.listen()
server.printUrls()

let timer
let closing = false
async function shutdown() {
  if (closing) return
  closing = true
  if (timer) clearInterval(timer)
  await server.close()
}

const stopFile = process.env.SPELLCONTEXT_STOP_FILE
if (stopFile) timer = setInterval(() => { if (existsSync(stopFile)) void shutdown() }, 250)
process.once('SIGINT', shutdown)
process.once('SIGTERM', shutdown)
