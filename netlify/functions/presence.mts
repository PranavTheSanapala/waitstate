import { getStore } from '@netlify/blobs'
import type { Config, Context } from '@netlify/functions'
import { checkIn, peek, sweep, validId } from '../lib/presence'

const answer = (count: number) => Response.json({ count }, { headers: { 'cache-control': 'no-store' } })

export default async (req: Request, context: Context) => {
  // Previews get a store of their own, so testing never inflates the real count.
  const store = getStore({ name: `presence-${context.deploy.context}`, consistency: 'strong' })
  if (req.method === 'GET') return answer(await peek(store, Date.now()))

  const body: unknown = await req.json().catch(() => null)
  const id = (body as { id?: unknown } | null)?.id
  if (!validId(id)) return new Response('Bad id', { status: 400 })

  const { count, stale } = await checkIn(store, id, Date.now())
  if (stale.length > 0) context.waitUntil(sweep(store, stale))
  return answer(count)
}

export const config: Config = {
  path: '/api/presence',
  method: ['GET', 'POST'],
  // This has to be a list. Netlify's build ignores a plain 'ip' and limits the whole site instead,
  // which would stop the counter at about 30 visitors.
  rateLimit: { action: 'rate_limit', aggregateBy: ['ip', 'domain'], windowSize: 60, windowLimit: 40 },
}
