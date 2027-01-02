import type { Precision } from './engine/hardware'
import { takesTurns } from './engine/decode'
import { num, QUANT_LABEL } from './format'
import { evaluate, MAX_USERS, type Scenario } from './state/scenario'

export interface Suggestion {
  label: string
  effect: string
  patch: Partial<Scenario>
}

const NARROWER: Partial<Record<Precision, Precision>> = { fp16: 'fp8', fp8: 'fp4' }

/** One-tap changes for the main rig, each run through the engine first. */
export function suggest(s: Scenario): Suggestion[] {
  const now = evaluate(s)[0]!
  const { estimate: e, hardware, rig } = now
  const out: Suggestion[] = []
  const add = (label: string, patch: Partial<Scenario>, effect: (after: typeof e) => string) => {
    const after = evaluate({ ...s, ...patch })[0]!.estimate
    if (after.fits) out.push({ label, patch, effect: effect(after) })
  }
  const withUnits = (units: number) => ({ rigs: [{ ...rig, units }, ...s.rigs.slice(1)] })
  const perUser = (after: typeof e) => `${num(after.tokensPerSecondPerUser)} tok/s per user`

  const units = [1, 2, 4, 8].find((n) => n >= e.unitsNeeded && n <= hardware.maxUnits)
  let q = NARROWER[s.quant]
  if (!e.fits) {
    if (units) add(`Use ${units} × ${hardware.shortName}`, withUnits(units), perUser)
    while (q && !evaluate({ ...s, quant: q })[0]!.estimate.fits) q = NARROWER[q]
    if (q) add(`Switch to ${QUANT_LABEL[q]}`, { quant: q }, perUser)
    if (e.maxUsers >= 1) add(`Cut to ${e.maxUsers} users`, { users: e.maxUsers }, perUser)
    if (out.length === 0) {
      // Neither change is enough alone, so look for the smallest pair that is.
      const pairs = (['fp8', 'fp4'] as const).flatMap((quant) => [2, 4, 8].map((n) => ({ quant, n })))
      const pair = pairs.find(({ quant, n }) =>
        n <= hardware.maxUnits && evaluate({ ...s, quant, ...withUnits(n) })[0]!.estimate.fits)
      if (pair) add(`Use ${pair.n} × ${hardware.shortName} and ${QUANT_LABEL[pair.quant]}`, { quant: pair.quant, ...withUnits(pair.n) }, perUser)
    }
    return out
  }
  // Only offer a change that helps. A chip short on compute gains little from more users,
  // who would all wait longer for it.
  const gains = (patch: Partial<Scenario>, key: 'tokensPerSecondPerUser' | 'tokensPerSecondTotal', least: number) =>
    evaluate({ ...s, ...patch })[0]!.estimate[key] > e[key] * least
  if (takesTurns(now.workload) && gains({ sharing: 'together' }, 'tokensPerSecondPerUser', 1.05)) add('Let the cards work together', { sharing: 'together' }, perUser)
  if (q && gains({ quant: q }, 'tokensPerSecondPerUser', 1.05)) add(`Switch to ${QUANT_LABEL[q]}`, { quant: q }, perUser)
  const more = Math.min(MAX_USERS, s.users * 8, e.maxUsers)
  if (more > s.users && gains({ users: more }, 'tokensPerSecondTotal', 1.25)) {
    add(`Serve ${more} users`, { users: more }, (a) => `${num(a.tokensPerSecondTotal)} tok/s in total, ${num(a.tokensPerSecondPerUser)} each`)
  }
  return out
}
