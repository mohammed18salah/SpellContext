import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import backendFunction from './backend.mjs'

export default async function handleBackend(request, response) {
  const url = new URL(request.url, 'http://localhost')
  const hasBody = !['GET', 'HEAD'].includes(request.method)
  const result = await backendFunction.fetch(new Request(url, {
    method: request.method,
    headers: request.headers,
    body: hasBody ? Readable.toWeb(request) : undefined,
    duplex: 'half',
  }))
  response.writeHead(result.status, Object.fromEntries(result.headers))
  if (result.body) await pipeline(Readable.fromWeb(result.body), response)
  else response.end()
}
