import { useEffect, useState } from 'react'
import { HIDE_AFTER, nextBeat, noCounterHere, TIMEOUT_MS } from './heartbeat'

declare const __LIVE_COUNT__: boolean

/** crypto.randomUUID is missing in older browsers and on plain http, where calling it would throw. */
const randomId = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')

/** A random name for this tab. It survives a reload, so reloading does not count twice. */
function tabId(): string {
  const fresh = randomId()
  try {
    const kept = sessionStorage.getItem('tab')
    if (kept) return kept
    sessionStorage.setItem('tab', fresh)
  } catch {
    // Storage can be blocked. A reload then counts as a new visitor for two minutes.
  }
  return fresh
}

/** How many people have the site open. Null until the server answers. */
export function useLiveCount(): number | null {
  const [count, setCount] = useState<number | null>(null)
  useEffect(() => {
    if (!__LIVE_COUNT__) return
    const id = tabId()
    let timer: ReturnType<typeof setTimeout> | undefined
    let stopped = false
    let failures = 0
    let latest = 0

    const beat = async () => {
      clearTimeout(timer)
      if (stopped || document.hidden) return
      const mine = ++latest
      const abort = new AbortController()
      const limit = setTimeout(() => abort.abort(), TIMEOUT_MS)
      let answer: number | null = null
      try {
        const res = await fetch('/api/presence', {
          method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ id }),
          signal: abort.signal,
        })
        if (noCounterHere(res.status)) stopped = true
        const body: unknown = res.ok ? await res.json() : null
        const n = (body as { count?: unknown } | null)?.count
        if (typeof n === 'number') answer = n
      } catch {
        // Offline, timed out or not JSON: a failed check-in like any other.
      }
      clearTimeout(limit)
      // Coming back to the tab starts a new check-in, and an older one must not overrule it.
      if (mine !== latest) return
      failures = answer === null ? failures + 1 : 0
      if (answer !== null) setCount(answer)
      else if (stopped || failures >= HIDE_AFTER) setCount(null)
      if (!stopped) timer = setTimeout(beat, nextBeat(failures))
    }
    void beat()
    document.addEventListener('visibilitychange', beat)
    window.addEventListener('online', beat)
    return () => {
      stopped = true
      latest++
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', beat)
      window.removeEventListener('online', beat)
    }
  }, [])
  return count
}

export function LiveCount({ count }: { count: number | null }) {
  if (count === null) return null
  return (
    <span className="inline-flex items-center gap-2.5 whitespace-nowrap">
      <span className="pulse size-2 rounded-full bg-work" aria-hidden="true" />
      {count === 1 ? '1 here now' : `${count.toLocaleString('en-US')} here now`}
    </span>
  )
}
