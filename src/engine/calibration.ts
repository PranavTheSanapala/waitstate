import { COMPUTE_EFFICIENCY, estimateDecode, flopsPerToken } from './decode'
import { findHardware, type HardwareSpec, type Precision } from './hardware'
import { findModel, type ModelSpec } from './models'

/**
 * Published measurements, and what the engine says for the same setup. Points with
 * `fitted` set the engine's constants. The others were left out of the fit.
 */
export const MEASURED_SOURCE = 'https://arxiv.org/abs/2609.12923'
export const BATCH_SOURCE = 'https://github.com/Generated-Computers/GCPU/issues/2'
export const FULL_LOAD_SOURCE =
  'https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/perf-overview.md'
export const LLAMA_CUDA_SOURCE = 'https://github.com/ggml-org/llama.cpp/discussions/15013'
export const LLAMA_APPLE_SOURCE = 'https://github.com/ggml-org/llama.cpp/discussions/4167'
export const M2_ULTRA_SOURCE = 'https://github.com/ggml-org/llama.cpp/blob/master/benches/mac-m2-ultra/mac-m2-ultra.md'
export const RTX4090_SOURCE = 'https://github.com/XiongjieDai/GPU-Benchmarks-on-LLM-Inference'
export const GEFORCE_8BIT_SOURCE = 'https://github.com/ggml-org/llama.cpp/pull/3776'
export const GEFORCE_LONG_SOURCE = 'https://github.com/ggml-org/llama.cpp/pull/16991'
export const RTX5090_SOURCE = 'https://www.hardware-corner.net/en/rtx-5090-llm-benchmarks/'

const H100_NVL: HardwareSpec = { ...findHardware('h100')!, id: 'h100-nvl', memoryBytes: 94e9, bandwidth: 3.9e12 }

const M4_MAX = findHardware('m4max')!
/** Apple's smaller M4 chips, with the same compute per GPU core. */
const M4_MAX_32: HardwareSpec = { ...M4_MAX, id: 'm4max-32', shortName: 'M4 Max (32-core)', bandwidth: 0.41e12, flops: { fp16: 14.4e12 } }
const M4_PRO: HardwareSpec = { ...M4_MAX, id: 'm4pro', shortName: 'M4 Pro', bandwidth: 0.273e12, flops: { fp16: 9e12 } }
/** Two chips joined together. The source does not say which GPU it has; this is the 76-core one. */
export const M2_ULTRA: HardwareSpec = { ...M4_MAX, id: 'm2ultra', shortName: 'M2 Ultra', memoryBytes: 192e9, bandwidth: 0.8e12, flops: { fp16: 27.2e12 } }
const RTX_3090: HardwareSpec = {
  ...findHardware('rtx4090')!, id: 'rtx3090', shortName: 'RTX 3090', bandwidth: 0.936e12, flops: { fp16: 35.6e12 },
}

/** Tested by others, but not offered on the site. */
const QWEN3_8B: ModelSpec = {
  id: 'qwen3-8b', name: 'Qwen3 8B', totalParams: 8.19e9, activeParams: 8.19e9, layers: 36, heads: 32, kvHeads: 8, headDim: 128,
}
const LLAMA2_7B: ModelSpec = {
  id: 'llama2-7b', name: 'Llama 2 7B', totalParams: 6.74e9, activeParams: 6.74e9, layers: 32, heads: 32, kvHeads: 32, headDim: 128,
}
const QWEN25_7B: ModelSpec = {
  id: 'qwen25-7b', name: 'Qwen2.5 Coder 7B', totalParams: 7.62e9, activeParams: 7.62e9, layers: 28, heads: 28, kvHeads: 4, headDim: 128,
}
const OLMOE: ModelSpec = {
  id: 'olmoe', name: 'OLMoE 1B-7B (MoE)', totalParams: 6.92e9, activeParams: 1.28e9,
  layers: 16, heads: 16, kvHeads: 16, headDim: 128, moe: { experts: 64, perToken: 8 },
}

/**
 * One-user decode latency with vLLM in BF16 on an H100 NVL (94 GB, 3.9 TB/s):
 * "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper". All fitted.
 *
 * Its 32-user rows are not used. One of them needs 115 GB on this 94 GB card by the
 * paper's own cache formula, and it does not define "ms per token" for a batch.
 */
export const MEASURED = [
  { model: '8b', context: 2048, ms: 5.27 },
  { model: '8b', context: 8190, ms: 5.5 },
  { model: '14b', context: 16384, ms: 10.1 },
  { model: '32b', context: 32768, ms: 22.91 },
  { model: '30b-a3b', context: 16384, ms: 5.32 },
] as const

export type Measured = (typeof MEASURED)[number]

export const predictedMs = ({ model, context }: Measured): number =>
  estimateDecode({ model: findModel(model)!, quant: 'fp16', hardware: H100_NVL, units: 1, users: 1, context }).stepSeconds * 1000

export interface BatchPoint {
  model: ModelSpec
  users: number
  units: number
  /** Milliseconds per step, so per token for each user. */
  ms: number
  fitted: boolean
}

/** 128-token prompts and 256-token answers: the average length while writing. */
export const BATCH_CONTEXT = 256

/** The source gives tokens per second for all users together, prompts included. */
const run = (model: ModelSpec, fitted: boolean, totals: Record<number, number>, units = 1): BatchPoint[] =>
  Object.entries(totals).map(([users, total]) => ({ model, users: Number(users), units, ms: (Number(users) / total) * 1000, fitted }))

/** vLLM 0.32 in BF16 on H100 80 GB cards, 1 to 64 users. */
export const MEASURED_BATCHES: readonly BatchPoint[] = [
  ...run(findModel('8b')!, true, { 1: 159, 8: 1214.7, 16: 2348.3, 32: 4384.5, 64: 7720.8 }),
  ...run(QWEN3_8B, false, { 1: 153.6, 8: 1172.1, 16: 2276.1, 32: 4274.8, 64: 7399.5 }),
  ...run(OLMOE, false, { 1: 564.1, 8: 2290.9, 16: 3808.4, 32: 6310, 64: 10143.5 }),
  // One run on a shared machine, and what SPLIT_LAYER_SECONDS comes from.
  ...run(findModel('32b')!, true, { 64: 4057.9 }, 4),
]

export const predictedBatchMs = ({ model, users, units }: BatchPoint): number =>
  estimateDecode({ model, quant: 'fp16', hardware: findHardware('h100')!, units, users, context: BATCH_CONTEXT }).stepSeconds * 1000

export interface FullLoadPoint {
  model: string
  quant: Precision
  gpu: string
  units: number
  /** Tokens per second for each GPU, with 1,000-token prompts and answers. */
  perGpu: number
}

/** NVIDIA's own TensorRT-LLM figures with as many users as it takes. None fitted. */
export const MEASURED_FULL_LOAD: readonly FullLoadPoint[] = [
  { model: '70b', quant: 'fp4', gpu: 'b200', units: 1, perGpu: 6920 },
  { model: '70b', quant: 'fp8', gpu: 'h100', units: 2, perGpu: 2209 },
  { model: '70b', quant: 'fp8', gpu: 'h200', units: 2, perGpu: 2587 },
  { model: '30b-a3b', quant: 'fp4', gpu: 'b200', units: 1, perGpu: 26971 },
]

/**
 * Memory filled with users, each halfway through an answer. Their prompts have to be
 * read as well: one prompt token for every token written, at the cost of computing it.
 */
export function predictedFullLoad(p: FullLoadPoint): number {
  const model = findModel(p.model)!
  const hardware = findHardware(p.gpu)!
  const setup = { model, quant: p.quant, hardware, units: p.units, context: 1500 }
  const users = estimateDecode({ ...setup, users: 1 }).maxUsers
  const e = estimateDecode({ ...setup, users })
  const promptSeconds = (users * flopsPerToken(model, 500)) / (e.peakFlops * COMPUTE_EFFICIENCY)
  return users / (e.stepSeconds + promptSeconds) / p.units
}

export interface LlamaCppPoint {
  model: ModelSpec
  quant: Precision
  hardware: HardwareSpec
  /** Average length of the chat while it was being written. */
  context: number
  tokensPerSecond: number
  source: string
  fitted: boolean
  /** Set when the file tested is not the size the site assumes. */
  bytesPerParam?: number
}

const llama = (
  model: ModelSpec, quant: Precision, hardware: HardwareSpec, source: string, speeds: Record<number, number>,
  extra: { fitted?: boolean; bytesPerParam?: number } = {},
): LlamaCppPoint[] =>
  Object.entries(speeds).map(([context, tokensPerSecond]) => (
    { model, quant, hardware, source, context: Number(context), tokensPerSecond, fitted: false, ...extra }))

/** Q4_0, an older and smaller 4-bit format: 3.56 GiB for the 6.74 billion weights of Llama 2 7B. */
const Q4_0 = { bytesPerParam: (3.56 * 2 ** 30) / 6.74e9 }
const FITTED = { fitted: true }

const LLAMA3_8B = findModel('8b')!
const RTX_4090 = findHardware('rtx4090')!
const RTX_5090 = findHardware('rtx5090')!

/**
 * One user with llama.cpp, the usual choice on a desktop. The dense Qwen3 rows on the
 * RTX 5090 and the M4 Max rows set the desktop constants; the rest are checks.
 *
 * The Qwen3 files are Q4_K_XL. Their sizes were not published with the speeds, so they
 * are taken to be as large as Q4_K_M.
 */
export const MEASURED_LLAMA_CPP: readonly LlamaCppPoint[] = [
  ...llama(LLAMA2_7B, 'fp16', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 31.64 }, FITTED),
  ...llama(LLAMA2_7B, 'fp8', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 54.05 }, FITTED),
  ...llama(LLAMA2_7B, 'fp4', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 83.06 }, { ...FITTED, ...Q4_0 }),
  ...llama(QWEN3_8B, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 185.91, 8192: 169.78, 32768: 111.91 }, FITTED),
  ...llama(findModel('14b')!, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 123.79, 8192: 115.45, 32768: 82.35 }, FITTED),
  ...llama(findModel('32b')!, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 61.38, 8192: 55.53, 32768: 43.82 }, FITTED),

  ...llama(LLAMA2_7B, 'fp16', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 24.29 }),
  ...llama(LLAMA2_7B, 'fp8', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 43.87 }),
  ...llama(LLAMA2_7B, 'fp4', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 69.95 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp16', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 17.18 }),
  ...llama(LLAMA2_7B, 'fp8', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 30.69 }),
  ...llama(LLAMA2_7B, 'fp4', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 50.74 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_3090, LLAMA_CUDA_SOURCE, { 64: 161.89 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_4090, LLAMA_CUDA_SOURCE, { 64: 188.96 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_5090, LLAMA_CUDA_SOURCE, { 64: 300.4 }, Q4_0),
  // Answers of 512 to 8,192 tokens from an empty chat, so half of that on average.
  ...llama(LLAMA3_8B, 'fp16', RTX_4090, RTX4090_SOURCE, { 256: 54.84, 512: 54.34, 2048: 52.63, 4096: 50.88 }),
  ...llama(LLAMA3_8B, 'fp4', RTX_4090, RTX4090_SOURCE, { 256: 130.58, 512: 127.74, 2048: 119.44, 4096: 110.66 }),
  ...llama(LLAMA3_8B, 'fp16', RTX_3090, RTX4090_SOURCE, { 512: 46.51 }),
  ...llama(LLAMA3_8B, 'fp4', RTX_3090, RTX4090_SOURCE, { 512: 111.74 }),
  ...llama(findModel('30b-a3b')!, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 234.3, 8192: 170.49, 32768: 110.65 }),
  // The only 8-bit results found for a GeForce, from October 2023. The same table has the 4090
  // 16% slower in 4 bits than later versions, so today's 8-bit speeds are probably higher too.
  ...llama(LLAMA2_7B, 'fp8', RTX_3090, GEFORCE_8BIT_SOURCE, { 64: 87.1, 256: 82.33 }),
  ...llama(LLAMA2_7B, 'fp8', RTX_4090, GEFORCE_8BIT_SOURCE, { 64: 101.73, 256: 99.43 }),
  // November 2025, one tester on three cards, with an empty chat and a 32,768-token one.
  ...llama(LLAMA3_8B, 'fp4', RTX_3090, GEFORCE_LONG_SOURCE, { 64: 156.16, 32832: 80.87 }, Q4_0),
  ...llama(LLAMA3_8B, 'fp4', RTX_4090, GEFORCE_LONG_SOURCE, { 64: 182.63, 32832: 90.03 }, Q4_0),
  ...llama(LLAMA3_8B, 'fp4', RTX_5090, GEFORCE_LONG_SOURCE, { 64: 228.93, 32832: 115.34 }, Q4_0),
  // Written 32 tokens at a time after a chat of each length. Only the slowdown of the 7B sets a
  // constant, the Mac's cache cost. Its speeds are a check, and so is all of the 30B.
  ...llama(QWEN25_7B, 'fp8', M2_ULTRA, M2_ULTRA_SOURCE, { 16: 79.68, 4112: 74.7, 8208: 71.31, 16400: 65.93, 32784: 56.83 }),
  ...llama(findModel('30b-a3b')!, 'fp8', M2_ULTRA, M2_ULTRA_SOURCE, { 16: 78.97, 4112: 71.18, 8208: 65.11, 16400: 56.87, 32784: 45.26 }),
  // A server card, which the site takes to run server software. This shows what llama.cpp costs there.
  ...llama(LLAMA2_7B, 'fp4', findHardware('h100')!, LLAMA_CUDA_SOURCE, { 64: 280.74 }, Q4_0),
]

export const predictedLlamaCpp = ({ model, quant, hardware, context, bytesPerParam }: LlamaCppPoint): number =>
  estimateDecode({ model, quant, hardware, units: 1, users: 1, context, bytesPerParam }).tokensPerSecondPerUser
