import { computePrecision, isDesktop, type HardwareSpec, type Precision } from './hardware'
import type { ModelSpec } from './models'

const SERVER_BYTES: Record<Precision, number> = { fp16: 2, fp8: 1, fp4: 0.5 }
/**
 * llama.cpp files carry scales beside the weights. Q8_0 takes 34 bytes for 32 weights.
 * Q4_K_M, the usual 4-bit download, takes 4.9 bits: 4.58 GiB for Llama 3 8B.
 */
const DESKTOP_BYTES: Record<Precision, number> = { fp16: 2, fp8: 34 / 32, fp4: 4.9 / 8 }

/** Stored bytes for one weight, in the files this kind of chip usually runs. */
export const bytesPerParam = (hw: HardwareSpec, quant: Precision): number =>
  (isDesktop(hw) ? DESKTOP_BYTES : SERVER_BYTES)[quant]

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
/**
 * llama.cpp spends longer on each layer, and reads the cache less efficiently than
 * the weights. The GeForce figures are fitted to dense 4-bit models from two testers and
 * three cards, late 2025 and 2026, each tester counting equally. They sit between the two:
 * on the same RTX 5090, one alone would give 43 µs and 1.1, the other 14 µs and 0.85.
 * The Mac figures come from an M4 Max. It was only measured with short chats, so its cache figure comes from how much an M2 Ultra
 * slows down between an empty chat and 32,768 tokens.
 */
export const DESKTOP_LAYER_SECONDS = { gddr: 25e-6, unified: 90e-6 }
export const DESKTOP_CACHE_COST = { gddr: 1.2, unified: 1.7 }
/**
 * Long chats slow a mixture of experts more than that. Not fitted: with this the one tester
 * we have is up to 12% faster than us on an RTX 4090 and up to 23% slower on a 5090.
 */
export const GEFORCE_MOE_CACHE_COST = 1.4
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
  /** Overrides the stored size of a weight, for a file whose real size is known. */
  bytesPerParam?: number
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

/** Time to read a byte of the cache, against a byte of the weights. */
const cacheCost = (hw: HardwareSpec, model: ModelSpec): number => {
  if (hw.memoryKind === 'gddr') return model.moe ? GEFORCE_MOE_CACHE_COST : DESKTOP_CACHE_COST.gddr
  return hw.memoryKind === 'unified' ? DESKTOP_CACHE_COST.unified : 1
}

/** Fixed time one chip spends on each layer, whatever its size. */
export function layerSeconds(hw: HardwareSpec, model: ModelSpec): number {
  // Measured on GPUs. A pipeline of compiled chips has no kernels to start.
  if (hw.sharding === 'pipeline') return 0
  const dense = hw.memoryKind === 'gddr' || hw.memoryKind === 'unified' ? DESKTOP_LAYER_SECONDS[hw.memoryKind] : DENSE_LAYER_SECONDS
  return model.moe ? Math.max(dense, MOE_LAYER_SECONDS) : dense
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
  const weightSize = w.bytesPerParam ?? bytesPerParam(hw, w.quant)

  const weightBytes = model.totalParams * weightSize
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
  const weightsRead = paramsRead(model, group) * weightSize
  const cacheRead = group * kvBytesPerUser
  const bytesRead = weightsRead + cacheRead
  const memorySeconds = (weightsRead + cacheRead * cacheCost(hw, model)) / (hw.bandwidth * lanes * efficiency)
  const computeSeconds = (group * flops) / (chipFlops * lanes * COMPUTE_EFFICIENCY)
  const splitSeconds = !pipeline && chips > 1 ? w.splitLayerSeconds ?? SPLIT_LAYER_SECONDS : 0
  const overheadSeconds = model.layers * (layerSeconds(hw, model) + splitSeconds)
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
  return (hw.flops[computePrecision(hw, quant)]! / hw.bandwidth) * bytesPerParam(hw, quant)
}
