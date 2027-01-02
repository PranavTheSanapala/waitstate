import { computePrecision, isDesktop, type HardwareSpec, type Precision } from './hardware'
import { shareOfExperts } from './experts'
import type { ModelSpec } from './models'

/**
 * A 4-bit weight on a server brings a share of a scale: 8 bits for every 16 weights in NVFP4,
 * 8 bits for 32 in AMD's MXFP4, and 20 bits (a scale and a zero point) for 128 in AWQ, which
 * suits chips that have no 4-bit units. files.ts holds published files to these sizes.
 */
export const FOUR_BIT_BYTES = { nvfp4: 4.5 / 8, mxfp4: 4.25 / 8, awq: (4 + 20 / 128) / 8 }
/** Servers keep the word table and the output layer in 16 bits when they shrink the rest. */
const WIDE_BYTES = 2
/**
 * llama.cpp files carry scales beside the weights. Q8_0 takes 34 bytes for 32 weights.
 * Q4_K_M, the usual 4-bit download, takes 4.9 bits: 4.58 GiB for Llama 3 8B.
 */
const DESKTOP_BYTES: Record<Precision, number> = { fp16: 2, fp8: 34 / 32, fp4: 4.9 / 8 }

/**
 * Stored bytes for one weight, in the files this kind of chip usually runs. On a desktop it
 * is the average over the file. On a server it leaves out the two tables kept in 16 bits.
 */
export function bytesPerParam(hw: HardwareSpec, quant: Precision): number {
  if (isDesktop(hw)) return DESKTOP_BYTES[quant]
  if (quant !== 'fp4') return quant === 'fp8' ? 1 : 2
  if (hw.flops.fp4 === undefined) return FOUR_BIT_BYTES.awq
  return hw.id === 'mi355x' ? FOUR_BIT_BYTES.mxfp4 : FOUR_BIT_BYTES.nvfp4
}

/** The KV cache is kept in 16 bits whatever the weights use, as servers do by default. */
export const KV_BYTES = 2

/** Share of memory a server hands to weights and cache; the rest is runtime overhead. */
export const USABLE_MEMORY = 0.92

/**
 * Six figures fitted to published vLLM measurements, listed in calibration.ts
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
 * Weights stored in 8 or 4 bits have to be unpacked, and on a server a layer then costs this
 * much instead. Fitted to a 70B model in 8 bits on an H100, H200 and B200, which alone would
 * give 34, 49 and 64 µs. Both formats share it.
 */
export const PACKED_LAYER_SECONDS = 50e-6
/**
 * A server chip without 4-bit units also spends this long on every 4-bit weight it reads, to
 * widen it before it can calculate. Fitted to one result, Qwen3 32B on an H100 with one user.
 * A second tester's 70B then misses by as much in 4 bits as in 8, and the cost follows the
 * weights read and not the layers: see calibration.ts. The H200 has the same processor and no test.
 */
export const WIDEN_SECONDS_PER_WEIGHT = 0.11e-12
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
/**
 * The same cost between GeForce cards, from two testers of llama.cpp's `-sm tensor`: 36 µs in
 * October 2026 and 128 µs eight months earlier, without a tuned figure. 70 µs lies between them
 * too, so it is used here as well.
 */
export const SPLIT_LAYER_MEASURED_HOME = { fast: 36e-6, slow: 128e-6 }

/**
 * - turns: each card holds some layers and waits while the others do theirs (llama.cpp's default).
 *   More cards add room, not speed.
 * - together: every card works on a slice of every layer (llama.cpp's `-sm tensor`).
 */
export type CardSharing = 'turns' | 'together'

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
  /** How cards at home share the model. Left out, they take turns, as llama.cpp does unless told otherwise. */
  sharing?: CardSharing
  /** Overrides SPLIT_LAYER_SECONDS, to try the two ends of what was measured. */
  splitLayerSeconds?: number
  /** Overrides the average stored size of a weight, for a file whose real size is known. */
  bytesPerParam?: number
  /** Overrides which 4-bit format a server runs, for a result that names another one. */
  format?: keyof typeof FOUR_BIT_BYTES
}

export interface DecodeEstimate {
  fits: boolean
  /** Most users whose cache fits beside the weights. Infinity with no context. */
  maxUsers: number
  /** Fewest units that hold this workload. */
  unitsNeeded: number
  weightBytes: number
  /** Bytes of the weights that one step reads. Less than weightBytes when some are not needed. */
  weightReadBytes: number
  kvBytesPerUser: number
  usableBytes: number

  /** Time for every user to get one more token, in seconds. */
  stepSeconds: number
  /** What a step is made of. The three add up to it. */
  memorySeconds: number
  computeSeconds: number
  overheadSeconds: number
  /** The part of overheadSeconds that goes to widening 4-bit weights. 0 on chips with 4-bit units. */
  widenSeconds: number
  /** Share of the step the average chip spends computing. The rest is waiting. */
  computingShare: number
  tokensPerSecondPerUser: number
  tokensPerSecondTotal: number

  bound: 'memory' | 'compute'
  /** Operations done per byte read. */
  intensity: number
  /** Intensity at which the chip's compute, not its memory, becomes the limit. */
  ridge: number
  /** Operations per second achieved, and the ceilings it sits under: one card's, when cards take turns. */
  achievedFlops: number
  peakFlops: number
  effectiveBandwidth: number
  /** Share of peak compute in use, 0 to 1. */
  computeUtilization: number
  efficiency: number
  computePrecision: Precision
}

/** Several cards of which only one works at a time. A server's chips, and single ones, never do that. */
export const takesTurns = (w: Pick<Workload, 'hardware' | 'units' | 'sharing'>): boolean =>
  isDesktop(w.hardware) && w.units > 1 && w.sharing !== 'together'

export const kvBytesPerToken = (m: ModelSpec): number => 2 * m.layers * m.kvHeads * m.headDim * KV_BYTES

/**
 * Parameters read from memory in one step. A dense model reads all of them once,
 * however many users share the step. A mixture of experts reads the experts that
 * at least one user picked: see experts.ts for how many that is.
 */
export function paramsRead(m: ModelSpec, users: number): number {
  if (!m.moe) return m.activeParams
  const expertParams = (m.totalParams - m.activeParams) / (1 - m.moe.perToken / m.moe.experts)
  const shared = m.totalParams - expertParams
  return shared + expertParams * shareOfExperts(m.moe, users)
}

/**
 * Bytes the weights take in memory, and bytes of them read in one step. The output layer
 * is read for every token. The word table is only looked up, so in 8 and 4 bits it is not
 * counted as read. In 16 bits it is: the bandwidth figure was fitted that way, and leaving
 * it out there fits the measurements no better (3.5% off at worst instead of 3.1%).
 */
export function weightTraffic({ model, hardware: hw, quant, bytesPerParam: known, format }: Workload, users: number): { stored: number; read: number } {
  const size = known ?? (format && quant === 'fp4' ? FOUR_BIT_BYTES[format] : bytesPerParam(hw, quant))
  const params = paramsRead(model, users)
  if (known !== undefined || quant === 'fp16' || isDesktop(hw)) return { stored: model.totalParams * size, read: params * size }
  const table = model.tableParams ?? 0
  const wide = model.wideParams ?? 0
  return {
    stored: (model.totalParams - 2 * table - wide) * size + (2 * table + wide) * WIDE_BYTES,
    read: (params - 2 * table - wide) * size + (table + wide) * WIDE_BYTES,
  }
}

/** Time to read a byte of the cache, against a byte of the weights. */
const cacheCost = (hw: HardwareSpec, model: ModelSpec): number => {
  if (!isDesktop(hw)) return 1
  if (hw.memoryKind === 'gddr') return model.moe ? GEFORCE_MOE_CACHE_COST : DESKTOP_CACHE_COST.gddr
  return DESKTOP_CACHE_COST.unified
}

/** Fixed time one chip spends on each layer, whatever its size. The format only matters on a server. */
export function layerSeconds(hw: HardwareSpec, model: ModelSpec, quant: Precision): number {
  // Measured on GPUs. A pipeline of compiled chips has no kernels to start.
  if (hw.sharding === 'pipeline') return 0
  const dense = isDesktop(hw) ? DESKTOP_LAYER_SECONDS[hw.memoryKind as 'gddr' | 'unified']
    : quant === 'fp16' ? DENSE_LAYER_SECONDS : PACKED_LAYER_SECONDS
  return model.moe ? Math.max(dense, MOE_LAYER_SECONDS) : dense
}

/** Time all chips together spend widening the 4-bit weights of one step. */
function widenSeconds(w: Workload, users: number): number {
  const { model, hardware: hw } = w
  if (w.quant !== 'fp4' || isDesktop(hw) || hw.sharding === 'pipeline' || hw.flops.fp4 !== undefined) return 0
  const narrow = paramsRead(model, users) - 2 * (model.tableParams ?? 0) - (model.wideParams ?? 0)
  return narrow * WIDEN_SECONDS_PER_WEIGHT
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
  // Tensor sharding: one batch, all chips on it. Pipeline sharding: users split
  // into one group per chip, and each group sees one chip at a time. Cards taking turns
  // keep everyone in one batch, which then visits the cards one by one.
  const pipeline = hw.sharding === 'pipeline'
  const group = pipeline ? Math.ceil(users / chips) : users
  const turns = takesTurns(w)
  const lanes = pipeline || turns ? 1 : chips
  const working = turns ? 1 : chips

  const { stored: weightBytes, read: weightsRead } = weightTraffic(w, group)
  const kvBytesPerUser = kvBytesPerToken(model) * context
  const unitBytes = hw.memoryBytes * hw.chipsPerUnit * USABLE_MEMORY
  const usableBytes = unitBytes * w.units
  const neededBytes = weightBytes + users * kvBytesPerUser
  const spare = usableBytes - weightBytes
  const maxUsers = spare < 0 ? 0 : kvBytesPerUser === 0 ? Infinity : Math.floor(spare / kvBytesPerUser)

  const chipFlops = hw.flops[precision]!
  const peakFlops = chipFlops * working
  const effectiveBandwidth = hw.bandwidth * working * efficiency

  const flops = flopsPerToken(model, context)
  const cacheRead = group * kvBytesPerUser
  const bytesRead = weightsRead + cacheRead
  const memorySeconds = (weightsRead + cacheRead * cacheCost(hw, model)) / (hw.bandwidth * lanes * efficiency)
  const computeSeconds = (group * flops) / (chipFlops * lanes * COMPUTE_EFFICIENCY)
  const splitSeconds = !pipeline && !turns && chips > 1 ? w.splitLayerSeconds ?? SPLIT_LAYER_SECONDS : 0
  const widening = widenSeconds(w, group) / lanes
  const overheadSeconds = model.layers * (layerSeconds(hw, model, w.quant) + splitSeconds) + widening
  const stepSeconds = memorySeconds + computeSeconds + overheadSeconds

  const achievedFlops = (users * flops) / stepSeconds
  return {
    fits: neededBytes <= usableBytes,
    maxUsers,
    unitsNeeded: Math.max(1, Math.ceil(neededBytes / unitBytes)),
    weightBytes,
    weightReadBytes: weightsRead,
    kvBytesPerUser,
    usableBytes,
    stepSeconds,
    memorySeconds,
    computeSeconds,
    overheadSeconds,
    widenSeconds: widening,
    computingShare: computeSeconds / stepSeconds / (turns ? chips : 1),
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
