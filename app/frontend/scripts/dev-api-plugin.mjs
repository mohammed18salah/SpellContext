import handleBackend from '../api/http-handler.mjs'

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
          await handleBackend(request, response)
        } catch (error) {
          next(error)
        }
      })
    },
  }
}
