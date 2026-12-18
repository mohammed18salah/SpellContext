import { useEffect, useRef, useState } from 'react'
import { request } from './api'

export function useResource<T>(path: string) {
  const [value, setValue] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    request<T>(path, { signal: controller.signal }).then(data => {
      if (!controller.signal.aborted) { setValue(data); setError(null) }
    }).catch((reason: Error) => { if (!controller.signal.aborted) setError(reason.message) })
    return () => controller.abort()
  }, [path, revision])
  return { value, error, retry: () => { setError(null); setRevision(r => r + 1) } }
}

export function useAction<T>() {
  const active = useRef<AbortController | null>(null)
  const [value, setValue] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  useEffect(() => () => active.current?.abort(), [])

  function cancel(clear = false) {
    if (active.current) {
      active.current.abort()
      if (!clear) setNotice('Request cancelled.')
    }
    active.current = null
    setBusy(false)
    if (clear) { setValue(null); setError(null); setNotice(null) }
  }

  async function run(action: (signal: AbortSignal) => Promise<T>) {
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    setValue(null); setError(null); setNotice(null); setBusy(true)
    try {
      const data = await action(controller.signal)
      if (!controller.signal.aborted) setValue(data)
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'The request failed.')
    } finally {
      if (active.current === controller) { active.current = null; setBusy(false) }
    }
  }

  return { value, error, busy, notice, run, cancel }
}
