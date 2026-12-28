/** The few store calls presence needs. Netlify Blobs matches this shape. */
export interface PresenceStore {
  set(key: string, value: string): Promise<unknown>
  delete(key: string): Promise<unknown>
  list(options?: { prefix?: string }): Promise<{ blobs: { key: string }[] }>
}

/** Tabs report every BEAT_MS (src/components/heartbeat.ts), well inside one bucket. */
export const BUCKET_MS = 60_000

export const validId = (id: unknown): id is string => typeof id === 'string' && /^[a-z0-9-]{16,40}$/.test(id)

const bucketOf = (now: number) => Math.floor(now / BUCKET_MS)
const parse = (key: string) => {
  const slash = key.indexOf('/')
  return { bucket: Number(key.slice(0, slash)), id: key.slice(slash + 1) }
}

/**
 * Records one visitor and counts everyone seen in this minute or the last one.
 * Each visitor writes a key of their own, so simultaneous visits cannot overwrite
 * each other the way a shared counter would.
 */
export async function checkIn(store: PresenceStore, id: string, now: number): Promise<{ count: number; stale: string[] }> {
  const bucket = bucketOf(now)
  await store.set(`${bucket}/${id}`, '')
  const { here, stale } = await look(store, bucket)
  // The list can lag behind the write, and this visitor is certainly here.
  here.add(id)
  return { count: here.size, stale }
}

/** Counts without checking in, so a health check never adds a visitor. */
export const peek = async (store: PresenceStore, now: number) => (await look(store, bucketOf(now))).here.size

async function look(store: PresenceStore, bucket: number) {
  const { blobs } = await store.list()
  const here = new Set<string>()
  const stale: string[] = []
  for (const { key } of blobs) {
    const seen = parse(key)
    if (seen.bucket >= bucket - 1) here.add(seen.id)
    else stale.push(key)
  }
  return { here, stale }
}

/** Old check-ins are only clutter, so remove a batch at a time. */
export const sweep = (store: PresenceStore, stale: string[]) =>
  Promise.allSettled(stale.slice(0, 50).map((key) => store.delete(key)))
