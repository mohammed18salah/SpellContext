import { Readable } from 'node:stream'
import backendFunction from '../api/backend.mjs'

// Vite's development server serves the same function that the platform invokes in production.
export default function devApiPlugin() {
  return {
    name: 'spellcontext-dev-api',
    configureServer(server) {
      server.middlewares.use(async (request, response, next) => {
        const url = new URL(request.url, 'http://localhost')
        if (!url.pathname.startsWith('/api/') && !['/docs', '/openapi.json'].includes(url.pathname)) {
          next()
          return
        }
        try {
          const hasBody = !['GET', 'HEAD'].includes(request.method)
          const result = await backendFunction.fetch(new Request(url, {
            method: request.method,
            headers: request.headers,
            body: hasBody ? Readable.toWeb(request) : undefined,
            duplex: 'half',
          }))
          response.writeHead(result.status, Object.fromEntries(result.headers))
          if (result.body) Readable.fromWeb(result.body).pipe(response)
          else response.end()
        } catch (error) {
          next(error)
        }
      })
    },
  }
}
