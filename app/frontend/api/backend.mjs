function failure(status, code, message) {
  return Response.json({ error: { code, message, fields: [] } }, { status })
}

export default {
  async fetch(request) {
    const incoming = new URL(request.url)
    const path = incoming.pathname
    const isApi = path.startsWith('/api/') && path !== '/api/backend'
    if (!isApi && path !== '/docs' && path !== '/openapi.json') {
      return failure(404, 'http_error', 'Not Found')
    }

    const binding = process.env.SPELLCONTEXT_BACKEND_URL
    if (!binding) {
      return failure(503, 'backend_unavailable', 'The correction service is unavailable.')
    }

    try {
      const target = new URL(binding)
      target.pathname = path
      target.search = incoming.search
      const headers = new Headers()
      for (const header of ['accept', 'content-type']) {
        if (request.headers.has(header)) headers.set(header, request.headers.get(header))
      }
      const response = await fetch(target, {
        method: request.method,
        headers,
        body: request.body,
        duplex: 'half',
        redirect: 'manual',
        signal: AbortSignal.any([request.signal, AbortSignal.timeout(15_000)]),
      })
      const publicHeaders = new Headers()
      for (const header of ['allow', 'cache-control', 'content-disposition', 'content-type']) {
        if (response.headers.has(header)) publicHeaders.set(header, response.headers.get(header))
      }
      const redirect = response.headers.get('location')
      if (redirect) {
        const next = new URL(redirect, target)
        if (next.origin !== target.origin || next.pathname.startsWith('//')) {
          return failure(502, 'backend_redirect', 'The correction service returned an unexpected redirect.')
        }
        publicHeaders.set('location', next.pathname + next.search)
      }
      return new Response(response.body, { status: response.status, headers: publicHeaders })
    } catch (error) {
      if (error?.name === 'TimeoutError') {
        return failure(504, 'backend_timeout', 'The correction service took too long to respond.')
      }
      return failure(502, 'backend_unavailable', 'The correction service could not be reached.')
    }
  },
}
