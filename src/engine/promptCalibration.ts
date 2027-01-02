import {
  FASTGPU_SOURCE, GPT_OSS_120B, GPT_OSS_20B, LLAMA2_7B, LLAMA_APPLE_SOURCE, LLAMA_CUDA_SOURCE, M2_ULTRA, M2_ULTRA_SOURCE,
  M4_MAX_32, M4_PRO, QWEN25_7B, QWEN38_27B, QWEN3_8B, RTX4090_2025_SOURCE, RTX5090_SOURCE, SPHERON_SOURCE,
} from './calibration'
import type { Workload } from './decode'
import { firstTokenSeconds, promptSeconds } from './firstToken'
import { computePrecision, findHardware, isDesktop, type HardwareSpec, type Precision } from './hardware'
import { findModel, type ModelSpec } from './models'

/**
 * Published waits for a first token, and what firstToken.ts says for the same setup. Points with
 * `fitted` set its figures; the others were left out.
 */
export interface FirstTokenPoint {
  model: ModelSpec
  quant: Precision
  hardware: HardwareSpec
  /** Tokens in the prompt. */
  context: number
  /** Median wait, one user on an idle server. */
  ms: number
  source: string
  fitted: boolean
  format?: Workload['format']
}

const first = (
  source: string, model: ModelSpec, quant: Precision, gpu: string, waits: Record<number, number>,
  extra: { fitted?: boolean; format?: Workload['format'] } = {},
): FirstTokenPoint[] =>
  Object.entries(waits).map(([context, ms]) => (
    { model, quant, hardware: findHardware(gpu)!, context: Number(context), ms, source, fitted: false, ...extra }))

const LLAMA_70B = findModel('70b')!
const QWEN3_32B = findModel('32b')!
const AWQ = { format: 'awq' } as const
const MXFP4 = { format: 'mxfp4' } as const

/**
 * vLLM, late 2026, prompts of random words that nothing could have kept from before.
 *
 * Left out: Spheron's tests that send one prompt over and over, because the server then skips it, and its
 * SGLang results. SGLang answered the two B200 prompts in 47 and 204 ms where vLLM took 156 and 314, and
 * we are too fast even for that. FastGPU's waits with 16 or more users, who all send at once, are another
 * question. Its Qwen4 35B-A3B and Muse Glimmer have shapes we have not looked up.
 */
export const MEASURED_FIRST_TOKEN: readonly FirstTokenPoint[] = [
  ...first(SPHERON_SOURCE, LLAMA_70B, 'fp8', 'h100', { 1000: 138.9 }),
  ...first(SPHERON_SOURCE, LLAMA_70B, 'fp8', 'h200', { 1000: 132.8 }),
  ...first(SPHERON_SOURCE, LLAMA_70B, 'fp8', 'rtxpro6000', { 1000: 234.2 }),
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp16', 'h100', { 1000: 96.4 }),
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp16', 'rtxpro6000', { 1024: 161.6 }),
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp8', 'rtxpro6000', { 1024: 111 }),
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp4', 'rtxpro6000', { 1024: 90.9 }, { fitted: true }),
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp4', 'rtxpro6000', { 1024: 181.1 }, AWQ),
  // Its attention runs in 8 bits, which a chip with 4-bit units does at half the rate.
  ...first(SPHERON_SOURCE, QWEN38_27B, 'fp4', 'b200', { 1039: 155.5, 7664: 314.1 }),
  ...first(FASTGPU_SOURCE, QWEN3_8B, 'fp8', 'h100', { 1024: 28 }),
  ...first(FASTGPU_SOURCE, QWEN3_8B, 'fp8', 'rtxpro6000', { 1024: 36 }),
  ...first(FASTGPU_SOURCE, QWEN3_32B, 'fp4', 'h100', { 1024: 104 }, AWQ),
  ...first(FASTGPU_SOURCE, QWEN3_32B, 'fp4', 'rtxpro6000', { 1024: 197 }, AWQ),
  ...first(FASTGPU_SOURCE, GPT_OSS_20B, 'fp4', 'h100', { 1024: 27 }, MXFP4),
  ...first(FASTGPU_SOURCE, GPT_OSS_20B, 'fp4', 'rtxpro6000', { 1024: 31 }, MXFP4),
  ...first(FASTGPU_SOURCE, GPT_OSS_120B, 'fp4', 'h100', { 1024: 56 }, MXFP4),
  ...first(FASTGPU_SOURCE, GPT_OSS_120B, 'fp4', 'rtxpro6000', { 1024: 53 }, MXFP4),
]

export const predictedFirstTokenMs = ({ model, quant, hardware, context, format }: FirstTokenPoint): number =>
  firstTokenSeconds({ model, quant, hardware, units: 1, users: 1, context, format }) * 1000

/** llama.cpp publishes how fast it reads the next `tokens` of a chat that holds `before`. */
export interface PromptSpeedPoint {
  model: ModelSpec
  hardware: HardwareSpec
  before: number
  tokens: number
  tokensPerSecond: number
  source: string
  fitted: boolean
}

const reading = (
  source: string, model: ModelSpec, hardware: HardwareSpec, tokens: number, speeds: Record<number, number>, fitted = false,
): PromptSpeedPoint[] =>
  Object.entries(speeds).map(([before, tokensPerSecond]) => ({ model, hardware, before: Number(before), tokens, tokensPerSecond, source, fitted }))

const RTX_4090 = findHardware('rtx4090')!
const RTX_5090 = findHardware('rtx5090')!
const M4_MAX = findHardware('m4max')!
const QWEN3_14B = findModel('14b')!
const QWEN3_MOE = findModel('30b-a3b')!

/**
 * The 4090 and 5090 rows up to 32K come from one tester and set the GeForce figures; the longer ones check them.
 * The two Llama 2 rows are other people's. Left out: a 2024 test of the 4090, 30 to 60% slower than
 * today's llama.cpp, and the RTX 3090, whose rated 16-bit figure misses the units that do this work.
 * The M2 Ultra's 30B-A3B and 7B set how much a long chat slows a Mac, not how fast it starts.
 */
export const MEASURED_PROMPT_SPEED: readonly PromptSpeedPoint[] = [
  ...reading(RTX5090_SOURCE, QWEN3_8B, RTX_5090, 2048, { 4096: 10406.47, 8192: 8745.32, 32768: 3687.76 }, true),
  ...reading(RTX5090_SOURCE, QWEN3_14B, RTX_5090, 2048, { 4096: 6497.55, 8192: 5593.8, 32768: 2908.42 }, true),
  ...reading(RTX5090_SOURCE, QWEN3_32B, RTX_5090, 2048, { 4096: 2931.32, 8192: 2530.12, 32768: 1451.08 }, true),
  ...reading(RTX5090_SOURCE, QWEN3_MOE, RTX_5090, 2048, { 4096: 6630.42, 8192: 5799.28, 32768: 2877.53 }, true),
  ...reading(RTX4090_2025_SOURCE, QWEN3_8B, RTX_4090, 2048, { 4096: 9121, 8192: 7907, 16384: 5697, 32768: 4224 }, true),
  ...reading(RTX4090_2025_SOURCE, QWEN3_14B, RTX_4090, 2048, { 4096: 5358, 8192: 4621, 16384: 3355, 32768: 2511 }, true),
  ...reading(RTX4090_2025_SOURCE, QWEN3_32B, RTX_4090, 2048, { 4096: 2393, 8192: 2093, 16384: 1685 }, true),
  ...reading(RTX4090_2025_SOURCE, QWEN3_MOE, RTX_4090, 2048, { 4096: 6266, 8192: 5415, 16384: 3802, 32768: 2726 }, true),
  ...reading(LLAMA_APPLE_SOURCE, LLAMA2_7B, M4_MAX, 512, { 0: 885.68 }, true),

  ...reading(RTX5090_SOURCE, QWEN3_8B, RTX_5090, 2048, { 65536: 2211.55 }),
  ...reading(RTX5090_SOURCE, QWEN3_14B, RTX_5090, 2048, { 65536: 1707.24 }),
  ...reading(RTX5090_SOURCE, QWEN3_MOE, RTX_5090, 2048, { 65536: 1512.46 }),
  ...reading(RTX4090_2025_SOURCE, QWEN3_8B, RTX_4090, 2048, { 65536: 2614 }),
  ...reading(RTX4090_2025_SOURCE, QWEN3_14B, RTX_4090, 2048, { 65536: 1545 }),
  ...reading(RTX5090_SOURCE, GPT_OSS_20B, RTX_5090, 2048, { 4096: 9443.81 }),
  ...reading(LLAMA_CUDA_SOURCE, LLAMA2_7B, RTX_5090, 512, { 0: 14970.15 }),
  ...reading(LLAMA_CUDA_SOURCE, LLAMA2_7B, RTX_4090, 512, { 0: 14770.63 }),
  ...reading(LLAMA_APPLE_SOURCE, LLAMA2_7B, M4_MAX_32, 512, { 0: 713.93 }),
  ...reading(LLAMA_APPLE_SOURCE, LLAMA2_7B, M4_PRO, 512, { 0: 439.78 }),
  ...reading(M2_ULTRA_SOURCE, QWEN3_MOE, M2_ULTRA, 2048, { 0: 2453.11, 8192: 1145.51, 32768: 431.31 }),
  ...reading(M2_ULTRA_SOURCE, QWEN25_7B, M2_ULTRA, 2048, { 0: 1565.91, 8192: 1134.65, 32768: 612.21 }),
]

export const predictedPromptSpeed = (p: PromptSpeedPoint): number =>
  p.tokens / promptSeconds({ model: p.model, hardware: p.hardware, quant: 'fp4', units: 1 }, p.tokens, p.before)

interface WaitCheck {
  hardware: HardwareSpec
  moe: boolean
  /** Whether the chip calculated in 4 bits. */
  fourBit: boolean
  /** Measured wait over estimated wait: above 1, the estimate was too short. */
  ratio: number
}

const fourBit = (w: Pick<Workload, 'hardware' | 'quant' | 'format'>) =>
  !isDesktop(w.hardware) && w.format !== 'awq' && computePrecision(w.hardware, w.quant) === 'fp4'

const CHECKS: readonly WaitCheck[] = [
  ...MEASURED_FIRST_TOKEN.map((p) => ({ hardware: p.hardware, moe: !!p.model.moe, fourBit: fourBit(p), ratio: p.ms / predictedFirstTokenMs(p) })),
  ...MEASURED_PROMPT_SPEED.map((p) => ({ hardware: p.hardware, moe: !!p.model.moe, fourBit: false, ratio: predictedPromptSpeed(p) / p.tokensPerSecond })),
]

/** A chip is judged by its own results once it has this many. */
const ENOUGH = 3

/** Seconds the first token probably takes, stretched by the worst misses on setups like this one. Null when the user set the efficiency. */
export function firstTokenRange(w: Workload): { low: number; high: number } | null {
  if (w.efficiency !== undefined) return null
  const { hardware: hw } = w
  const desktop = isDesktop(hw)
  const tested = CHECKS.some((c) => c.hardware.id === hw.id)
  const alike = CHECKS.filter((c) => isDesktop(c.hardware) === desktop && (desktop
    ? c.hardware.memoryKind === hw.memoryKind && (hw.memoryKind === 'unified' || c.moe === !!w.model.moe)
    : !tested || c.fourBit === fourBit(w)))
  const own = alike.filter((c) => c.hardware.id === hw.id)
  const ratios = (own.length >= ENOUGH && hw.memoryKind !== 'unified' ? own : alike).map((c) => c.ratio)
  const wait = firstTokenSeconds(w)
  return { low: wait * Math.min(0.95, ...ratios), high: wait * Math.max(1.05, ...ratios) }
}
