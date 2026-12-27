import { useEffect, useState } from 'react'

const BEAT_MS = 45_000
declare const __LIVE_COUNT__: boolean

/** A random name for this tab. It survives a reload, so reloading does not count twice. */
function tabId(): string {
  const fresh = crypto.randomUUID()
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

    const beat = async () => {
      clearTimeout(timer)
      if (stopped || document.hidden) return
      try {
        const res = await fetch('/api/presence', {
          method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ id }),
        })
        const body: unknown = res.ok ? await res.json() : null
        const n = (body as { count?: unknown } | null)?.count
        if (typeof n !== 'number') throw new Error(`presence: ${res.status}`)
        failures = 0
        setCount(n)
      } catch {
        // No server here, or it is down. Show nothing instead of an old number.
        failures++
        setCount(null)
      }
      if (!stopped && failures < 3) {
        clearTimeout(timer)
        timer = setTimeout(beat, BEAT_MS)
      }
    }
    void beat()
    document.addEventListener('visibilitychange', beat)
    return () => {
      stopped = true
      clearTimeout(timer)
      document.removeEventListener('visibilitychange', beat)
    }
  }, [])
  return count
}

export function LiveCount({ count }: { count: number | null }) {
  if (count === null) return null
  return (
    <span className="inline-flex items-center gap-2.5 whitespace-nowrap">
      <span className="relative size-2.5" aria-hidden="true">
        <span className="pulse absolute inset-0 rounded-full bg-lit" />
        <span className="absolute inset-0 rounded-full bg-lit" />
      </span>
      {count === 1 ? 'Just you here now' : `${count.toLocaleString('en-US')} people here now`}
    </span>
  )
}
