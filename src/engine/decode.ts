import { computePrecision, type HardwareSpec, type Precision } from './hardware'
import type { ModelSpec } from './models'

export const BYTES_PER_PARAM: Record<Precision, number> = { fp16: 2, fp8: 1, fp4: 0.5 }

/** The KV cache is kept in 16 bits whatever the weights use, as servers do by default. */
export const KV_BYTES = 2

/** Share of memory a server hands to weights and cache; the rest is runtime overhead. */
export const USABLE_MEMORY = 0.92

/**
 * Share of peak bandwidth that decode really gets. Fitted to one-user H100 NVL
 * measurements (arXiv 2609.12923); see test/calibration.test.ts. The dense value
 * agrees across four points, the MoE value rests on a single one.
 */
export const DENSE_EFFICIENCY = 0.8
export const MOE_EFFICIENCY = 0.4

export interface Workload {
  model: ModelSpec
  quant: Precision
  hardware: HardwareSpec
  /** Units of the hardware: GPUs, or whole racks. */
  units: number
  users: number
  /** Tokens already in each user's conversation. 0 leaves the KV cache out. */
  context: number
  /** Overrides the calibrated bandwidth efficiency (0 to 1). */
  efficiency?: number
}

export interface DecodeEstimate {
  fits: boolean
  /** Most users whose cache fits beside the weights. Infinity with no context. */
  maxUsers: number
  /** Fewest units that hold this workload. */
  unitsNeeded: number
  weightBytes: number
  kvBytesPerUser: number
  usableBytes: number

  /** Time for every user to get one more token, in seconds. */
  stepSeconds: number
  /** The two halves of a step. They overlap, so the longer one sets the pace. */
  memorySeconds: number
  computeSeconds: number
  tokensPerSecondPerUser: number
  tokensPerSecondTotal: number

  bound: 'memory' | 'compute'
  /** Operations done per byte read. */
  intensity: number
  /** Intensity at which the chip's compute, not its memory, becomes the limit. */
  ridge: number
  /** Operations per second achieved, and the ceilings it sits under. */
  achievedFlops: number
  peakFlops: number
  effectiveBandwidth: number
  /** Share of peak compute in use, 0 to 1. */
  computeUtilization: number
  efficiency: number
  computePrecision: Precision
}

export const kvBytesPerToken = (m: ModelSpec): number => 2 * m.layers * m.kvHeads * m.headDim * KV_BYTES

/**
 * Parameters read from memory in one step. A dense model reads all of them once,
 * however many users share the step. A mixture of experts reads the experts that
 * at least one user picked, assuming users pick independently and evenly.
 */
export function paramsRead(m: ModelSpec, users: number): number {
  if (!m.moe) return m.activeParams
  const share = m.moe.perToken / m.moe.experts
  const expertParams = (m.totalParams - m.activeParams) / (1 - share)
  const shared = m.totalParams - expertParams
  return shared + expertParams * (1 - (1 - share) ** users)
}

/** Two operations per active weight, plus attention over the cached tokens. */
export function flopsPerToken(m: ModelSpec, context: number): number {
  return 2 * m.activeParams + 4 * m.layers * m.heads * m.headDim * context
}

export const defaultEfficiency = (m: ModelSpec): number => (m.moe ? MOE_EFFICIENCY : DENSE_EFFICIENCY)

export function estimateDecode(w: Workload): DecodeEstimate {
  const { model, hardware: hw, users, context } = w
  const chips = hw.chipsPerUnit * w.units
  const efficiency = w.efficiency ?? defaultEfficiency(model)
  const precision = computePrecision(hw, w.quant)
  const bytesPerParam = BYTES_PER_PARAM[w.quant]

  const weightBytes = model.totalParams * bytesPerParam
  const kvBytesPerUser = kvBytesPerToken(model) * context
  const unitBytes = hw.memoryBytes * hw.chipsPerUnit * USABLE_MEMORY
  const usableBytes = unitBytes * w.units
  const neededBytes = weightBytes + users * kvBytesPerUser
  const spare = usableBytes - weightBytes
  const maxUsers = spare < 0 ? 0 : kvBytesPerUser === 0 ? Infinity : Math.floor(spare / kvBytesPerUser)

  const chipFlops = hw.flops[precision]!
  const peakFlops = chipFlops * chips
  const effectiveBandwidth = hw.bandwidth * chips * efficiency

  // Tensor sharding: one batch, all chips on it. Pipeline sharding: users split
  // into one group per chip, and each group sees one chip at a time.
  const pipeline = hw.sharding === 'pipeline'
  const group = pipeline ? Math.ceil(users / chips) : users
  const lanes = pipeline ? 1 : chips

  const flops = flopsPerToken(model, context)
  const bytesRead = paramsRead(model, group) * bytesPerParam + group * kvBytesPerUser
  const memorySeconds = bytesRead / (hw.bandwidth * lanes * efficiency)
  const computeSeconds = (group * flops) / (chipFlops * lanes)
  const stepSeconds = Math.max(memorySeconds, computeSeconds)

  const achievedFlops = (users * flops) / stepSeconds
  return {
    fits: neededBytes <= usableBytes,
    maxUsers,
    unitsNeeded: Math.max(1, Math.ceil(neededBytes / unitBytes)),
    weightBytes,
    kvBytesPerUser,
    usableBytes,
    stepSeconds,
    memorySeconds,
    computeSeconds,
    tokensPerSecondPerUser: 1 / stepSeconds,
    tokensPerSecondTotal: users / stepSeconds,
    bound: computeSeconds >= memorySeconds ? 'compute' : 'memory',
    intensity: (group * flops) / bytesRead,
    ridge: chipFlops / (hw.bandwidth * efficiency),
    achievedFlops,
    peakFlops,
    effectiveBandwidth,
    computeUtilization: achievedFlops / peakFlops,
    efficiency,
    computePrecision: precision,
  }
}

/** Fewest users at which compute becomes the limit, ignoring memory size. Null if never. */
export function computeBoundAt(w: Workload, limit = 1_000_000): number | null {
  const isCompute = (users: number) => estimateDecode({ ...w, users }).bound === 'compute'
  if (!isCompute(limit)) return null
  let lo = 1
  let hi = limit
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2)
    if (isCompute(mid)) hi = mid
    else lo = mid + 1
  }
  return lo
}

/**
 * How lopsided the chip is: calculations it can do in the time one weight takes to
 * arrive at full rated bandwidth. One user's token needs two per weight.
 */
export function calculationsPerWeight(hw: HardwareSpec, quant: Precision): number {
  return (hw.flops[computePrecision(hw, quant)]! / hw.bandwidth) * BYTES_PER_PARAM[quant]
}
