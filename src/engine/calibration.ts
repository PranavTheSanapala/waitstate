import { type CardSharing, COMPUTE_EFFICIENCY, estimateDecode, flopsPerToken, type FOUR_BIT_BYTES } from './decode'
import { EXPERT_COUNTS } from './experts'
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
export const RTX4090_2025_SOURCE = 'https://www.hardware-corner.net/rtx-4090-llm-benchmarks/'
export const GEFORCE_2026_SOURCE = 'https://computingforgeeks.com/rtx-3090-vs-5090-for-local-ai/'
export const RTX5090_OS_SOURCE = 'https://github.com/ggml-org/llama.cpp/issues/28196'
/** Two RTX 3090s under llama.cpp, one against two cards and both ways of sharing. */
export const TWO_3090_SOURCE = 'https://computingforgeeks.com/build-dual-rtx-3090-llm/'
export const TWO_3090_LONG_SOURCE = 'https://computingforgeeks.com/dual-gpu-llm-build-pcie-power/'
export const TENSOR_SPLIT_SOURCE = 'https://github.com/ikawrakow/ik_llama.cpp/discussions/1247'
export const SPHERON_SOURCE = 'https://github.com/spheronai/gpu-benchmarks/blob/main/data/catalog.csv'
export const RED_HAT_SOURCE = 'https://arxiv.org/abs/2411.02355'
export const FASTGPU_RAW_SOURCE = 'https://github.com/founden-bot/llm-serving-gpu-benchmarks/blob/main/raw/RTX-PRO-6000.jsonl'
/** Sends `vllm bench serve --dataset-name random`: 1,024 random tokens, and 512 back whatever they say. */
export const FASTGPU_SCRIPT = 'https://github.com/founden-bot/llm-serving-gpu-benchmarks/blob/main/time_serving.py'
export const FASTGPU_SOURCE =
  'https://github.com/founden-bot/fastgpu-cloud-gpu-prices/blob/main/benchmarks/2026-12-26-llm-serving-gpu-benchmarks.csv'

const H100_NVL: HardwareSpec = { ...findHardware('h100')!, id: 'h100-nvl', memoryBytes: 94e9, bandwidth: 3.9e12 }

const M4_MAX = findHardware('m4max')!
/** Apple's smaller M4 chips, with the same compute per GPU core. */
export const M4_MAX_32: HardwareSpec = { ...M4_MAX, id: 'm4max-32', shortName: 'M4 Max (32-core)', bandwidth: 0.41e12, flops: { fp16: 14.4e12 } }
export const M4_PRO: HardwareSpec = { ...M4_MAX, id: 'm4pro', shortName: 'M4 Pro', bandwidth: 0.273e12, flops: { fp16: 9e12 } }
/** Two chips joined together. The source does not say which GPU it has; this is the 76-core one. */
export const M2_ULTRA: HardwareSpec = { ...M4_MAX, id: 'm2ultra', shortName: 'M2 Ultra', memoryBytes: 192e9, bandwidth: 0.8e12, flops: { fp16: 27.2e12 } }
const RTX_3090: HardwareSpec = {
  ...findHardware('rtx4090')!, id: 'rtx3090', shortName: 'RTX 3090', bandwidth: 0.936e12, flops: { fp16: 35.6e12 },
}

/** Tested by others, but not offered on the site. */
export const QWEN3_8B: ModelSpec = {
  id: 'qwen3-8b', name: 'Qwen3 8B', totalParams: 8.19e9, activeParams: 8.19e9, tableParams: 151936 * 4096, layers: 36, heads: 32, kvHeads: 8, headDim: 128,
}
export const LLAMA2_7B: ModelSpec = {
  id: 'llama2-7b', name: 'Llama 2 7B', totalParams: 6.74e9, activeParams: 6.74e9, layers: 32, heads: 32, kvHeads: 32, headDim: 128,
}
export const QWEN25_7B: ModelSpec = {
  id: 'qwen25-7b', name: 'Qwen2.5 Coder 7B', totalParams: 7.62e9, activeParams: 7.62e9, layers: 28, heads: 28, kvHeads: 4, headDim: 128,
}
/** Three layers in four use linear attention and keep no cache. In an empty chat that hardly shows. */
const QWEN35_27B: ModelSpec = {
  id: 'qwen35-27b', name: 'Qwen3.5 27B', totalParams: 26.9e9, activeParams: 26.9e9, layers: 64, heads: 24, kvHeads: 4, headDim: 256,
}
/** Its config gives the same shape as Qwen3.5 27B. */
export const QWEN38_27B: ModelSpec = { ...QWEN35_27B, id: 'qwen38-27b', name: 'Qwen3.8 27B' }
/** Nobody has counted its experts, so its users pick evenly here, which makes us too slow. */
const OLMOE: ModelSpec = {
  id: 'olmoe', name: 'OLMoE 1B-7B (MoE)', totalParams: 6.92e9, activeParams: 1.28e9,
  layers: 16, heads: 16, kvHeads: 16, headDim: 128, moe: { experts: 64, perToken: 8 },
}

/**
 * gpt-oss from its config: experts of 3 x 2880 x 2880 weights in MXFP4, all the rest in 16 bits.
 * FastGPU's script sends random words, so its users share experts as counted for those.
 */
const gptOss = (name: string, layers: number, experts: number, evenness: number): ModelSpec => {
  const tableParams = 201088 * 2880
  const wideParams = layers * 2 * (4096 + 512) * 2880
  const picked = (n: number) => 2 * tableParams + wideParams + layers * n * 3 * 2880 * 2880
  return {
    id: name, name: `${name} (MoE)`, totalParams: picked(experts), activeParams: picked(4), tableParams, wideParams,
    layers, heads: 64, kvHeads: 8, headDim: 64, moe: { experts, perToken: 4, evenness },
  }
}
export const GPT_OSS_20B = gptOss('gpt-oss-20b', 24, 32, EXPERT_COUNTS.gptOss20bRandom.evenness)
export const GPT_OSS_120B = gptOss('gpt-oss-120b', 36, 128, EXPERT_COUNTS.gptOss120bRandom.evenness)
/** Like Qwen3.5 27B, most of its layers keep no cache. Active weights: all but 248 of 256 experts a layer. */
const QWEN36_MOE: ModelSpec = {
  id: 'qwen36-35b-a3b', name: 'Qwen3.6 35B-A3B (MoE)', totalParams: 35e9, activeParams: 35e9 - 40 * 248 * 3 * 2048 * 512,
  tableParams: 248320 * 2048, layers: 40, heads: 16, kvHeads: 2, headDim: 256, moe: { experts: 256, perToken: 8 },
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

export interface ServerPoint {
  model: ModelSpec
  quant: Precision
  hardware: HardwareSpec
  units?: number
  users: number
  /** Average length of the chat while it was being written. */
  context: number
  /** Median milliseconds between two tokens of one user. */
  ms: number
  source: string
  fitted: boolean
  /** The 4-bit format of the file, when it is not the one the site assumes for this chip. */
  format?: keyof typeof FOUR_BIT_BYTES
}

const server = (
  source: string, model: ModelSpec, quant: Precision, gpu: string, context: number, times: Record<number, number>,
  extra: { fitted?: boolean; units?: number; format?: ServerPoint['format'] } = {},
): ServerPoint[] =>
  Object.entries(times).map(([users, ms]) => (
    { model, quant, hardware: findHardware(gpu)!, users: Number(users), context, ms, source, fitted: false, ...extra }))

/**
 * vLLM on rented servers, late 2026, from two companies that rent out or compare GPUs. The
 * 70B rows set PACKED_LAYER_SECONDS and the 32B in 4 bits sets WIDEN_SECONDS_PER_WEIGHT. The rest are checks.
 *
 * The last three rows are older, from "Give Me BF16 or Give Me Death?" (vLLM 0.6.4, late 2024).
 * It gives seconds per answer, so these are the time for 1,024 tokens minus the time for 128,
 * over the 896 between them, which cancels the reading of the prompt (256 tokens). It does not say
 * which H100 it has, but 32 ms for 72 GB is faster than the PCIe card's 2 TB/s. Its A100 is left out because the
 * site has none: there, 8 and 4 bits both lose about 8 to 9 ms against an estimate without widening.
 *
 * Left out: Qwen3.8 27B in 8 bits, whose file keeps some layers in 16, and FastGPU's 64 and 256
 * users, where the time between tokens includes waiting for other people's prompts. AIMultiple
 * has Qwen3 32B in 4 bits on an H100 at 69.9 tok/s, but its 16-bit speed is 40% below everyone else's.
 * Also left out: Qwen3.6 with several users, because Spheron sent every user the same prompt. They
 * then pick the same experts, and 32 of them wait only 1.6 times as long as one (we say 2.9).
 * FastGPU's raw logs name the RTX PRO 6000 they rented as the Server Edition, the one listed on the site, so
 * being 4 to 9% too slow there is our own miss. Spheron does not name its edition; the other one has 12% more bandwidth.
 */
export const MEASURED_SERVERS: readonly ServerPoint[] = [
  ...server(SPHERON_SOURCE, findModel('70b')!, 'fp8', 'h100', 1250, { 1: 26.87 }, { fitted: true }),
  ...server(SPHERON_SOURCE, findModel('70b')!, 'fp8', 'h200', 1250, { 1: 20.79 }, { fitted: true }),
  ...server(SPHERON_SOURCE, findModel('70b')!, 'fp8', 'b200', 348, { 1: 15.2 }, { fitted: true }),
  ...server(SPHERON_SOURCE, findModel('8b')!, 'fp16', 'h100', 348, { 1: 6.3 }),
  ...server(SPHERON_SOURCE, QWEN38_27B, 'fp16', 'h100', 1250, { 1: 19.69 }),
  ...server(SPHERON_SOURCE, QWEN38_27B, 'fp16', 'h200', 348, { 1: 15 }),
  ...server(FASTGPU_SOURCE, QWEN3_8B, 'fp8', 'h100', 1280, { 1: 4.67, 16: 5.91 }),
  ...server(FASTGPU_SOURCE, findModel('32b')!, 'fp4', 'h100', 1280, { 1: 12.9 }, { fitted: true }),
  ...server(FASTGPU_SOURCE, findModel('32b')!, 'fp4', 'h100', 1280, { 16: 15.35 }),
  ...server(SPHERON_SOURCE, findModel('8b')!, 'fp16', 'rtxpro6000', 348, { 1: 11.4 }),
  ...server(SPHERON_SOURCE, QWEN38_27B, 'fp16', 'rtxpro6000', 1280, { 1: 37.68 }),
  ...server(SPHERON_SOURCE, findModel('70b')!, 'fp8', 'rtxpro6000', 1250, { 1: 51.69 }),
  ...server(FASTGPU_SOURCE, QWEN3_8B, 'fp8', 'rtxpro6000', 1280, { 1: 7.23, 16: 9.5 }),
  ...server(FASTGPU_SOURCE, findModel('32b')!, 'fp4', 'rtxpro6000', 1280, { 1: 14.84, 16: 19.58 }, { format: 'awq' }),
  ...server(SPHERON_SOURCE, QWEN36_MOE, 'fp8', 'h100', 348, { 1: 3.7 }),
  ...server(SPHERON_SOURCE, QWEN36_MOE, 'fp16', 'h200', 348, { 1: 3.9 }),
  ...server(SPHERON_SOURCE, QWEN36_MOE, 'fp8', 'rtxpro6000', 348, { 1: 4.8 }),
  ...server(FASTGPU_SOURCE, GPT_OSS_20B, 'fp4', 'h100', 1280, { 1: 3.34, 16: 5.92 }, { format: 'mxfp4' }),
  ...server(FASTGPU_SOURCE, GPT_OSS_120B, 'fp4', 'h100', 1280, { 1: 4.79, 16: 11.37 }, { format: 'mxfp4' }),
  ...server(FASTGPU_SOURCE, GPT_OSS_20B, 'fp4', 'rtxpro6000', 1280, { 1: 3.84, 16: 7.86 }, { format: 'mxfp4' }),
  ...server(FASTGPU_SOURCE, GPT_OSS_120B, 'fp4', 'rtxpro6000', 1280, { 1: 5.3, 16: 15.43 }, { format: 'mxfp4' }),
  ...server(RED_HAT_SOURCE, findModel('70b')!, 'fp16', 'h100', 832, { 1: (1000 * (31.3 - 4)) / 896 }, { units: 2 }),
  ...server(RED_HAT_SOURCE, findModel('70b')!, 'fp8', 'h100', 832, { 1: (1000 * (32.8 - 4.2)) / 896 }),
  ...server(RED_HAT_SOURCE, findModel('70b')!, 'fp4', 'h100', 832, { 1: (1000 * (28.6 - 3.7)) / 896 }),
]

export const predictedServerMs = ({ model, quant, hardware, units = 1, users, context, format }: ServerPoint): number =>
  estimateDecode({ model, quant, hardware, units, users, context, format }).stepSeconds * 1000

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
/** A file whose size was published with its speeds, in GiB. */
const file = (gib: number, model: ModelSpec) => ({ bytesPerParam: (gib * 2 ** 30) / model.totalParams })

const LLAMA3_8B = findModel('8b')!
const RTX_4090 = findHardware('rtx4090')!
const RTX_5090 = findHardware('rtx5090')!
const QWEN3_14B = findModel('14b')!
const QWEN3_32B = findModel('32b')!
const QWEN3_MOE = findModel('30b-a3b')!
/** The Q4_K_XL files of one tester, who gives their sizes on the RTX 4090 page only. */
const XL_8B = file(4.79, QWEN3_8B)
const XL_14B = file(8.53, QWEN3_14B)
const XL_32B = file(18.64, QWEN3_32B)
const XL_MOE = file(16.47, QWEN3_MOE)

/**
 * One user with llama.cpp, the usual choice on a desktop. The M4 Max rows set the Mac's
 * constants, and the dense rows of two testers set the GeForce's. The rest are checks.
 */
export const MEASURED_LLAMA_CPP: readonly LlamaCppPoint[] = [
  ...llama(LLAMA2_7B, 'fp16', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 31.64 }, FITTED),
  ...llama(LLAMA2_7B, 'fp8', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 54.05 }, FITTED),
  ...llama(LLAMA2_7B, 'fp4', M4_MAX, LLAMA_APPLE_SOURCE, { 64: 83.06 }, { ...FITTED, ...Q4_0 }),
  ...llama(QWEN3_8B, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 185.91, 8192: 169.78, 32768: 111.91 }, { ...FITTED, ...XL_8B }),
  ...llama(QWEN3_14B, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 123.79, 8192: 115.45, 32768: 82.35 }, { ...FITTED, ...XL_14B }),
  ...llama(QWEN3_32B, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 61.38, 8192: 55.53, 32768: 43.82 }, { ...FITTED, ...XL_32B }),

  ...llama(LLAMA2_7B, 'fp16', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 24.29 }),
  ...llama(LLAMA2_7B, 'fp8', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 43.87 }),
  ...llama(LLAMA2_7B, 'fp4', M4_MAX_32, LLAMA_APPLE_SOURCE, { 64: 69.95 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp16', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 17.18 }),
  ...llama(LLAMA2_7B, 'fp8', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 30.69 }),
  ...llama(LLAMA2_7B, 'fp4', M4_PRO, LLAMA_APPLE_SOURCE, { 64: 50.74 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_3090, LLAMA_CUDA_SOURCE, { 64: 161.89 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_4090, LLAMA_CUDA_SOURCE, { 64: 188.96 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_5090, LLAMA_CUDA_SOURCE, { 64: 300.4 }, Q4_0),
  // Someone else in the same discussion, August 2025, with both cards at their default power.
  ...llama(LLAMA2_7B, 'fp4', RTX_3090, LLAMA_CUDA_SOURCE, { 64: 155.36 }, Q4_0),
  ...llama(LLAMA2_7B, 'fp4', RTX_5090, LLAMA_CUDA_SOURCE, { 64: 248.57 }, Q4_0),
  // Answers of 512 to 8,192 tokens from an empty chat, so half of that on average.
  ...llama(LLAMA3_8B, 'fp16', RTX_4090, RTX4090_SOURCE, { 256: 54.84, 512: 54.34, 2048: 52.63, 4096: 50.88 }),
  ...llama(LLAMA3_8B, 'fp4', RTX_4090, RTX4090_SOURCE, { 256: 130.58, 512: 127.74, 2048: 119.44, 4096: 110.66 }),
  ...llama(LLAMA3_8B, 'fp16', RTX_3090, RTX4090_SOURCE, { 512: 46.51 }),
  ...llama(LLAMA3_8B, 'fp4', RTX_3090, RTX4090_SOURCE, { 512: 111.74 }),
  ...llama(QWEN3_MOE, 'fp4', RTX_5090, RTX5090_SOURCE, { 4096: 234.3, 8192: 170.49, 32768: 110.65 }, XL_MOE),
  // The same tester's RTX 4090, November 2025.
  ...llama(QWEN3_8B, 'fp4', RTX_4090, RTX4090_2025_SOURCE, { 4096: 131, 8192: 119.36, 16384: 96.12, 32768: 77.42 }, { ...FITTED, ...XL_8B }),
  ...llama(QWEN3_14B, 'fp4', RTX_4090, RTX4090_2025_SOURCE, { 4096: 82.82, 8192: 77.46, 16384: 63.21, 32768: 55.49 }, { ...FITTED, ...XL_14B }),
  ...llama(QWEN3_32B, 'fp4', RTX_4090, RTX4090_2025_SOURCE, { 4096: 38.89, 8192: 36.94, 16384: 33.83 }, { ...FITTED, ...XL_32B }),
  ...llama(QWEN3_MOE, 'fp4', RTX_4090, RTX4090_2025_SOURCE, { 4096: 195.78, 8192: 171.94, 16384: 130.11, 32768: 102.57 }, XL_MOE),
  // October 2026, a second tester, on rented cards. Q4_K_M files; the 8B's size is the usual one.
  // The 5090 at 8K varied by 10% between runs. Rows with an 8-bit cache are left out.
  ...llama(LLAMA3_8B, 'fp4', RTX_3090, GEFORCE_2026_SOURCE, { 64: 147.1 }, { ...FITTED, ...file(4.58, LLAMA3_8B) }),
  ...llama(QWEN3_32B, 'fp4', RTX_3090, GEFORCE_2026_SOURCE, { 64: 38.91, 8256: 35.6, 16448: 32.8 }, { ...FITTED, ...file(18.4, QWEN3_32B) }),
  ...llama(LLAMA3_8B, 'fp4', RTX_5090, GEFORCE_2026_SOURCE, { 64: 277.8 }, { ...FITTED, ...file(4.58, LLAMA3_8B) }),
  ...llama(QWEN3_32B, 'fp4', RTX_5090, GEFORCE_2026_SOURCE, { 64: 74.52, 8256: 62.83, 16448: 61.8, 32832: 53.3 }, { ...FITTED, ...file(18.4, QWEN3_32B) }),
  // The only 8-bit results found for a GeForce, from October 2023. The same table has the 4090
  // 16% slower in 4 bits than later versions, so today's 8-bit speeds are probably higher too.
  ...llama(LLAMA2_7B, 'fp8', RTX_3090, GEFORCE_8BIT_SOURCE, { 64: 87.1, 256: 82.33 }),
  ...llama(LLAMA2_7B, 'fp8', RTX_4090, GEFORCE_8BIT_SOURCE, { 64: 101.73, 256: 99.43 }),
  // November 2025, one tester on three cards, with an empty chat and a 32,768-token one.
  ...llama(LLAMA3_8B, 'fp4', RTX_3090, GEFORCE_LONG_SOURCE, { 64: 156.16, 32832: 80.87 }, Q4_0),
  ...llama(LLAMA3_8B, 'fp4', RTX_4090, GEFORCE_LONG_SOURCE, { 64: 182.63, 32832: 90.03 }, Q4_0),
  ...llama(LLAMA3_8B, 'fp4', RTX_5090, GEFORCE_LONG_SOURCE, { 64: 228.93, 32832: 115.34 }, Q4_0),
  // September 2026, the one RTX 5090 whose system is known: Ubuntu 26.04 on the machine itself, driver 610.43,
  // llama.cpp b10809. Answers of 400 tokens from an empty chat.
  ...llama(QWEN35_27B, 'fp4', RTX_5090, RTX5090_OS_SOURCE, { 200: 81.82 }, file(15.65, QWEN35_27B)),
  ...llama(QWEN3_MOE, 'fp4', RTX_5090, RTX5090_OS_SOURCE, { 200: 376.9 }, file(17.28, QWEN3_MOE)),
  // Written 32 tokens at a time after a chat of each length. Only the slowdown of the 7B sets a
  // constant, the Mac's cache cost. Its speeds are a check, and so is all of the 30B.
  ...llama(QWEN25_7B, 'fp8', M2_ULTRA, M2_ULTRA_SOURCE, { 16: 79.68, 4112: 74.7, 8208: 71.31, 16400: 65.93, 32784: 56.83 }),
  ...llama(findModel('30b-a3b')!, 'fp8', M2_ULTRA, M2_ULTRA_SOURCE, { 16: 78.97, 4112: 71.18, 8208: 65.11, 16400: 56.87, 32784: 45.26 }),
  // A server card, which the site takes to run server software. This shows what llama.cpp costs there.
  ...llama(LLAMA2_7B, 'fp4', findHardware('h100')!, LLAMA_CUDA_SOURCE, { 64: 280.74 }, Q4_0),
]

export const predictedLlamaCpp = ({ model, quant, hardware, context, bytesPerParam }: LlamaCppPoint): number =>
  estimateDecode({ model, quant, hardware, units: 1, users: 1, context, bytesPerParam }).tokensPerSecondPerUser

export interface SharedCardsPoint extends LlamaCppPoint {
  units: number
  sharing: CardSharing
}

const cards = (sharing: CardSharing, units: number, points: LlamaCppPoint[]): SharedCardsPoint[] =>
  points.map((p) => ({ ...p, sharing, units }))

const LLAMA_70B = findModel('70b')!

/**
 * One user on several GeForce cards, none of it used for tuning. Left out of the last source: its 8B
 * in long chats on two cards, which fell to 27 tokens per second just before it ran out of memory.
 */
export const MEASURED_SHARED_CARDS: readonly SharedCardsPoint[] = [
  // 2024, answers of 1,024 tokens. The software is old, but the same table has one card of each kind.
  ...[[2, 53.27, 122.56], [4, 52.69, 117.61], [8, 52.12, 116.13]].flatMap(([n, wide, packed]) => cards('turns', n!, [
    ...llama(LLAMA3_8B, 'fp16', RTX_4090, RTX4090_SOURCE, { 512: wide! }),
    ...llama(LLAMA3_8B, 'fp4', RTX_4090, RTX4090_SOURCE, { 512: packed! }),
  ])),
  ...cards('turns', 2, llama(LLAMA_70B, 'fp4', RTX_4090, RTX4090_SOURCE, { 512: 19.06 })),
  ...cards('turns', 2, llama(LLAMA_70B, 'fp4', RTX_3090, RTX4090_SOURCE, { 512: 16.29 })),
  // October 2026, llama.cpp b11741, cards held to 290 W.
  ...cards('turns', 2, llama(LLAMA_70B, 'fp4', RTX_3090, TWO_3090_LONG_SOURCE, { 64: 19.5, 8256: 18.3 }, file(39.59, LLAMA_70B))),
  ...cards('together', 2, llama(LLAMA_70B, 'fp4', RTX_3090, TWO_3090_LONG_SOURCE, { 64: 31.9, 8256: 29.9 }, file(39.59, LLAMA_70B))),
  ...cards('together', 2, llama(QWEN3_32B, 'fp4', RTX_3090, TWO_3090_SOURCE, { 64: 59.8 }, file(18.4, QWEN3_32B))),
  // February 2026, a second tester, on a much earlier version.
  ...cards('together', 2, llama(LLAMA3_8B, 'fp4', RTX_3090, TENSOR_SPLIT_SOURCE, { 64: 129.08 }, Q4_0)),
  ...cards('together', 2, llama(LLAMA_70B, 'fp4', RTX_3090, TENSOR_SPLIT_SOURCE, { 64: 27.67 }, Q4_0)),
  ...cards('together', 4, llama(LLAMA_70B, 'fp4', RTX_3090, TENSOR_SPLIT_SOURCE, { 64: 47.95, 8256: 44.01, 32832: 40.15 }, Q4_0)),
  ...cards('together', 4, llama(GPT_OSS_120B, 'fp4', RTX_3090, TENSOR_SPLIT_SOURCE, { 64: 122.89, 8256: 109.76, 32832: 109.93 }, file(59.02, GPT_OSS_120B))),
]

export const predictedSharedCards = ({ model, quant, hardware, units, sharing, context, bytesPerParam }: SharedCardsPoint): number =>
  estimateDecode({ model, quant, hardware, units, sharing, users: 1, context, bytesPerParam }).tokensPerSecondPerUser
