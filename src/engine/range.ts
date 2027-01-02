import {
  MEASURED, MEASURED_BATCHES, MEASURED_FULL_LOAD, MEASURED_LLAMA_CPP, MEASURED_SERVERS, MEASURED_SHARED_CARDS,
  predictedBatchMs, predictedFullLoad, predictedLlamaCpp, predictedMs, predictedServerMs, predictedSharedCards,
} from './calibration'
import { estimateDecode, SPLIT_LAYER_MEASURED, SPLIT_LAYER_MEASURED_HOME, takesTurns, type Workload } from './decode'
import { isDesktop, type Precision } from './hardware'
import { findModel } from './models'

/** One published result, reduced to how far the estimate was from it. */
export interface Check {
  quant: Precision
  desktop: boolean
  moe: boolean
  users: number
  units: number
  /** Measured speed over estimated speed: below 1, the estimate was too fast. */
  ratio: number
}

export const CHECKS: readonly Check[] = [
  ...MEASURED.map((p) => ({ quant: 'fp16' as const, desktop: false, moe: !!findModel(p.model)!.moe, users: 1, units: 1, ratio: predictedMs(p) / p.ms })),
  ...MEASURED_BATCHES.map((p) => ({ quant: 'fp16' as const, desktop: false, moe: !!p.model.moe, users: p.users, units: p.units, ratio: predictedBatchMs(p) / p.ms })),
  ...MEASURED_FULL_LOAD.map((p) => ({ quant: p.quant, desktop: false, moe: !!findModel(p.model)!.moe, users: Infinity, units: p.units, ratio: p.perGpu / predictedFullLoad(p) })),
  ...MEASURED_SERVERS.map((p) => ({ quant: p.quant, desktop: false, moe: !!p.model.moe, users: p.users, units: p.units ?? 1, ratio: predictedServerMs(p) / p.ms })),
  ...MEASURED_LLAMA_CPP.map((p) => ({ quant: p.quant, desktop: isDesktop(p.hardware), moe: !!p.model.moe, users: 1, units: 1, ratio: p.tokensPerSecond / predictedLlamaCpp(p) })),
  // Cards working together are covered by the two measured costs below instead.
  ...MEASURED_SHARED_CARDS.filter((p) => p.sharing === 'turns')
    .map((p) => ({ quant: p.quant, desktop: true, moe: !!p.model.moe, users: 1, units: p.units, ratio: p.tokensPerSecond / predictedSharedCards(p) })),
]

/** Chips with no published result we could use, or in Groq's case only one. */
const UNCHECKED = new Set(['mi355x', 'rubin', 'groq-rack'])

/** Even the best-checked setups miss by up to this much. */
export const LEAST_MISS = 0.05

export interface SpeedRange {
  /** Tokens per second for each user. The estimate always lies between them. */
  low: number
  high: number
  /**
   * What the width rests on.
   * - checked: results for the same kind of chip, number format and model
   * - unchecked: every miss on other chips, because this one has no results of its own
   */
  basis: 'checked' | 'unchecked'
  /** How many published results it rests on. */
  results: number
}

/**
 * Where the real speed probably lies: the estimate, stretched by the worst misses
 * seen on setups like this one. It is a record of past errors and not a statistical
 * interval. Null when the user set the efficiency, since no check covers that.
 */
export function speedRange(w: Workload): SpeedRange | null {
  if (w.efficiency !== undefined) return null
  const unchecked = UNCHECKED.has(w.hardware.id)
  const desktop = isDesktop(w.hardware)
  const alike = CHECKS.filter((c) => {
    if (unchecked) return true
    if (c.desktop && c.units > 1 && !takesTurns(w)) return false
    // Mixtures of experts miss in their own way, and llama.cpp at home not as servers do.
    // Which experts many users share is a guess that does not touch a single user.
    if (c.moe) return !!w.model.moe && c.desktop === desktop && (w.users > 1 || c.users === 1)
    if (c.quant !== w.quant) return false
    if (c.desktop !== desktop) return false
    // In 16 bits, sharing is covered by the two measured costs below.
    return c.quant !== 'fp16' || c.units === 1 || desktop
  })
  const ratios = alike.map((c) => c.ratio)
  const sharing = desktop ? SPLIT_LAYER_MEASURED_HOME : SPLIT_LAYER_MEASURED
  const speed = (splitLayerSeconds?: number) => estimateDecode({ ...w, splitLayerSeconds }).tokensPerSecondPerUser
  return {
    low: speed(sharing.slow) * Math.min(1 - LEAST_MISS, ...ratios),
    high: speed(sharing.fast) * Math.max(1 + LEAST_MISS, ...ratios),
    basis: unchecked ? 'unchecked' : 'checked',
    results: alike.length,
  }
}
