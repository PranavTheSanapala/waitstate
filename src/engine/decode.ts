import { computePrecision, type HardwareSpec, type Precision } from './hardware'
import type { ModelSpec } from './models'

export const BYTES_PER_PARAM: Record<Precision, number> = { fp16: 2, fp8: 1, fp4: 0.5 }

/** The KV cache is kept in 16 bits whatever the weights use, as servers do by default. */
export const KV_BYTES = 2

/** Share of memory a server hands to weights and cache; the rest is runtime overhead. */
export const USABLE_MEMORY = 0.92

/**
 * Four figures fitted to published vLLM measurements, listed in calibration.ts
 * with the ones held back to check them.
 *
 * A step is the time to read memory, plus the time to compute, plus a fixed cost
 * per layer. Taking only the slower of the first two is the textbook roofline, but
 * within a layer the reads and the arithmetic hardly overlap: it came out up to 19%
 * too fast with 64 users.
 */
export const BANDWIDTH_EFFICIENCY = 0.88
export const COMPUTE_EFFICIENCY = 0.8
/** Starting kernels and moving on to the next layer. Routing to experts costs more. */
export const DENSE_LAYER_SECONDS = 20e-6
export const MOE_LAYER_SECONDS = 60e-6
/** Chips that share every layer swap results twice per layer. Two engines on four H100s needed this much. */
export const SPLIT_LAYER_MEASURED = { fast: 32e-6, slow: 113e-6 }
/** Between the two, so the weakest figure here. */
export const SPLIT_LAYER_SECONDS = 70e-6

export interface Workload {
  model: ModelSpec
  quant: Precision
  hardware: HardwareSpec
  /** Units of the hardware: GPUs, or whole racks. */
  units: number
  users: number
  /** Tokens already in each user's conversation. 0 leaves the KV cache out. */
  context: number
  /** Overrides the share of rated bandwidth reached (0 to 1). */
  efficiency?: number
  /** Overrides SPLIT_LAYER_SECONDS, to try the two ends of what was measured. */
  splitLayerSeconds?: number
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
  /** What a step is made of. The three add up to it. */
  memorySeconds: number
  computeSeconds: number
  overheadSeconds: number
  /** Share of the step spent computing. The rest is waiting. */
  computingShare: number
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

export function estimateDecode(w: Workload): DecodeEstimate {
  const { model, hardware: hw, users, context } = w
  const chips = hw.chipsPerUnit * w.units
  const efficiency = w.efficiency ?? BANDWIDTH_EFFICIENCY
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
  const computeSeconds = (group * flops) / (chipFlops * lanes * COMPUTE_EFFICIENCY)
  // Measured on GPUs. A pipeline of compiled chips has no kernels to start.
  const layerSeconds = pipeline
    ? 0
    : (model.moe ? MOE_LAYER_SECONDS : DENSE_LAYER_SECONDS) + (chips > 1 ? w.splitLayerSeconds ?? SPLIT_LAYER_SECONDS : 0)
  const overheadSeconds = model.layers * layerSeconds
  const stepSeconds = memorySeconds + computeSeconds + overheadSeconds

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
    overheadSeconds,
    computingShare: computeSeconds / stepSeconds,
    tokensPerSecondPerUser: 1 / stepSeconds,
    tokensPerSecondTotal: users / stepSeconds,
    bound: computeSeconds >= memorySeconds ? 'compute' : 'memory',
    intensity: (group * flops) / bytesRead,
    ridge: (chipFlops * COMPUTE_EFFICIENCY) / (hw.bandwidth * efficiency),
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
