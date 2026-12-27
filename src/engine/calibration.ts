import { COMPUTE_EFFICIENCY, estimateDecode, flopsPerToken } from './decode'
import { findHardware, type HardwareSpec, type Precision } from './hardware'
import { findModel, type ModelSpec } from './models'

/**
 * Published measurements, and what the engine says for the same setup. Points with
 * `fitted` set the engine's four constants. The others were left out of the fit.
 */
export const MEASURED_SOURCE = 'https://arxiv.org/abs/2609.12923'
export const BATCH_SOURCE = 'https://github.com/Generated-Computers/GCPU/issues/2'
export const FULL_LOAD_SOURCE =
  'https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/developer-guide/perf-overview.md'

const H100_NVL: HardwareSpec = { ...findHardware('h100')!, id: 'h100-nvl', memoryBytes: 94e9, bandwidth: 3.9e12 }

/** Tested by others, but not offered on the site. */
const QWEN3_8B: ModelSpec = {
  id: 'qwen3-8b', name: 'Qwen3 8B', totalParams: 8.19e9, activeParams: 8.19e9, layers: 36, heads: 32, kvHeads: 8, headDim: 128,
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
