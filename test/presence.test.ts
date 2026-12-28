import { expect, it } from 'vitest'
import { BUCKET_MS, checkIn, peek, sweep, validId, type PresenceStore } from '../netlify/lib/presence'
import { config } from '../netlify/functions/presence.mjs'
import { BEAT_MS, nextBeat, TIMEOUT_MS } from '../src/components/heartbeat'

function memoryStore() {
  const keys = new Set<string>()
  const store: PresenceStore = {
    set: async (key) => keys.add(key),
    delete: async (key) => keys.delete(key),
    list: async () => ({ blobs: [...keys].map((key) => ({ key })) }),
  }
  return { keys, store }
}
const ana = 'aaaaaaaa-0000-4000'
const ben = 'bbbbbbbb-0000-4000'
const start = 1000 * BUCKET_MS

it('counts each visitor once, however often they check in', async () => {
  const { store } = memoryStore()
  expect((await checkIn(store, ana, start)).count).toBe(1)
  expect((await checkIn(store, ana, start + 45_000)).count).toBe(1)
  expect((await checkIn(store, ana, start + 90_000)).count).toBe(1)
  expect((await checkIn(store, ben, start + 91_000)).count).toBe(2)
})

it('forgets visitors who stop checking in, and clears their keys', async () => {
  const { keys, store } = memoryStore()
  await checkIn(store, ana, start)
  const later = await checkIn(store, ben, start + 2 * BUCKET_MS)
  expect(later.count).toBe(1)
  await sweep(store, later.stale)
  expect([...keys]).toEqual([`1002/${ben}`])
})

it('only accepts plain random ids', () => {
  expect(validId(crypto.randomUUID())).toBe(true)
  for (const bad of ['', 'short', '../../../etc/passwd-file', 'a'.repeat(41), 42, null]) expect(validId(bad)).toBe(false)
})

it('lets a health check read the count without adding to it', async () => {
  const { keys, store } = memoryStore()
  expect(await peek(store, start)).toBe(0)
  await checkIn(store, ana, start)
  expect(await peek(store, start + 1000)).toBe(1)
  expect(keys.size).toBe(1)
})

it('keeps a visitor counted through one failed check-in', () => {
  // Someone stays counted for at least one bucket after checking in.
  expect(BEAT_MS + nextBeat(1)).toBeLessThan(BUCKET_MS)
  expect(BEAT_MS + TIMEOUT_MS).toBeLessThan(BUCKET_MS)
})

it('slows down during an outage but never gives up', () => {
  const waits = Array.from({ length: 200 }, (_, i) => nextBeat(i + 1))
  expect(waits.slice(0, 3)).toEqual([5_000, 15_000, 45_000])
  expect(Math.max(...waits)).toBe(300_000)
})

it('limits each address, not the whole site', () => {
  // Written as a plain string, Netlify silently drops it and shares one limit between all visitors.
  expect(config.rateLimit).toMatchObject({ aggregateBy: ['ip', 'domain'] })
})
