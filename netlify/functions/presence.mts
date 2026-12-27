import { getStore } from '@netlify/blobs'
import type { Config, Context } from '@netlify/functions'
import { checkIn, sweep, validId } from '../lib/presence'

export default async (req: Request, context: Context) => {
  const body: unknown = await req.json().catch(() => null)
  const id = (body as { id?: unknown } | null)?.id
  if (!validId(id)) return new Response('Bad id', { status: 400 })

  // Previews get a store of their own, so testing never inflates the real count.
  const store = getStore({ name: `presence-${context.deploy.context}`, consistency: 'strong' })
  const { count, stale } = await checkIn(store, id, Date.now())
  if (stale.length > 0) context.waitUntil(sweep(store, stale))
  return Response.json({ count }, { headers: { 'cache-control': 'no-store' } })
}

export const config: Config = {
  path: '/api/presence',
  method: 'POST',
  rateLimit: { action: 'rate_limit', aggregateBy: 'ip', windowSize: 60, windowLimit: 40 },
}
