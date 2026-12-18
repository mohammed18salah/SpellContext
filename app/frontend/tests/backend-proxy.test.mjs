import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { once } from 'node:events'
import test from 'node:test'
import handler from '../api/backend.mjs'

test('the public function forwards only the API and docs through its runtime binding', async () => {
  const server = createServer(async (request, response) => {
    if (request.url === '/api/health/') {
      response.writeHead(307, { location: `http://${request.headers.host}/api/health` })
      response.end()
      return
    }
    const chunks = []
    for await (const chunk of request) chunks.push(chunk)
    response.writeHead(200, { 'Content-Type': 'application/json' })
    response.end(JSON.stringify({
      path: request.url,
      method: request.method,
      body: Buffer.concat(chunks).toString(),
    }))
  }).listen(0, '127.0.0.1')
  await once(server, 'listening')
  const original = process.env.SPELLCONTEXT_BACKEND_URL
  try {
    delete process.env.SPELLCONTEXT_BACKEND_URL
    const send = (path, options) => handler.fetch(new Request(`https://public.example${path}`, options))
    assert.equal((await send('/api/health')).status, 503)

    process.env.SPELLCONTEXT_BACKEND_URL = `http://127.0.0.1:${server.address().port}`
    const body = '{"text":"I walked acress the street.","position":2}'
    const response = await send('/api/correct/context?probe=1', {
      method: 'POST', body, headers: { 'Content-Type': 'application/json' },
    })
    assert.deepEqual(await response.json(), {
      path: '/api/correct/context?probe=1', method: 'POST', body,
    })
    for (const path of ['/docs', '/openapi.json']) {
      assert.equal((await (await send(path)).json()).path, path)
    }
    const redirect = await send('/api/health/')
    assert.equal(redirect.status, 307)
    assert.equal(redirect.headers.get('location'), '/api/health')
    assert.equal((await send('/api/backend')).status, 404)
    assert.equal((await send('/assets/index.js')).status, 404)
  } finally {
    if (original === undefined) delete process.env.SPELLCONTEXT_BACKEND_URL
    else process.env.SPELLCONTEXT_BACKEND_URL = original
    server.close()
    await once(server, 'close')
  }
})
