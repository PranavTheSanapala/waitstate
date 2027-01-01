import { EXPERT_COUNTS, type Experts } from './experts'

/** Everything the decode model needs to know about a language model. */
export interface ModelSpec {
  id: string
  name: string
  /** All stored parameters. Sets how much memory the weights take. */
  totalParams: number
  /** Parameters one token uses. Equal to totalParams for dense models. */
  activeParams: number
  /**
   * Weights in the word table that turns tokens into numbers: vocabulary times width, from
   * the model's config. The output layer that turns them back is a second one of this size.
   * Left out for models only used to check 16-bit or llama.cpp speeds, which don't need it.
   */
  tableParams?: number
  /** Other weights that stay in 16 bits when the rest is shrunk: all of the attention, in gpt-oss. */
  wideParams?: number
  layers: number
  heads: number
  kvHeads: number
  headDim: number
  /** Mixture of experts: how many experts a layer has, how many a token uses, and how alike users pick. */
  moe?: Experts
}

const B = 1e9

export const MODELS: readonly ModelSpec[] = [
  { id: '8b', name: 'Llama 3.1 8B', totalParams: 8.03 * B, activeParams: 8.03 * B, tableParams: 128256 * 4096, layers: 32, heads: 32, kvHeads: 8, headDim: 128 },
  { id: '14b', name: 'Qwen3 14B', totalParams: 14.8 * B, activeParams: 14.8 * B, tableParams: 151936 * 5120, layers: 40, heads: 40, kvHeads: 8, headDim: 128 },
  { id: '30b-a3b', name: 'Qwen3 30B-A3B (MoE)', totalParams: 30.5 * B, activeParams: 3.3 * B, tableParams: 151936 * 2048, layers: 48, heads: 32, kvHeads: 4, headDim: 128, moe: { experts: 128, perToken: 8, evenness: EXPERT_COUNTS.qwen3.evenness } },
  { id: '32b', name: 'Qwen3 32B', totalParams: 32.8 * B, activeParams: 32.8 * B, tableParams: 151936 * 5120, layers: 64, heads: 64, kvHeads: 8, headDim: 128 },
  { id: '70b', name: 'Llama 3.1 70B', totalParams: 70.6 * B, activeParams: 70.6 * B, tableParams: 128256 * 8192, layers: 80, heads: 64, kvHeads: 8, headDim: 128 },
  { id: '405b', name: 'Llama 3.1 405B', totalParams: 405.9 * B, activeParams: 405.9 * B, tableParams: 128256 * 16384, layers: 126, heads: 128, kvHeads: 8, headDim: 128 },
]

export const CUSTOM_MIN_B = 1
export const CUSTOM_MAX_B = 700

/**
 * A dense model of any size. Its layer, head and vocabulary sizes are interpolated between
 * the dense presets, so its KV cache is an estimate, not a published figure.
 */
export function customModel(billions: number): ModelSpec {
  const size = Math.min(CUSTOM_MAX_B, Math.max(CUSTOM_MIN_B, billions))
  const dense = MODELS.filter((m) => !m.moe)
  const x = Math.log(size * B)
  let hi = dense.findIndex((m) => Math.log(m.totalParams) >= x)
  if (hi === -1) hi = dense.length - 1
  hi = Math.max(1, hi)
  const a = dense[hi - 1]!
  const b = dense[hi]!
  const t = (x - Math.log(a.totalParams)) / (Math.log(b.totalParams) - Math.log(a.totalParams))
  const mix = (p: number, q: number) => Math.max(1, Math.round(p * (q / p) ** t))
  return {
    id: `${size}b-custom`,
    name: `Custom ${size}B`,
    totalParams: size * B,
    activeParams: size * B,
    tableParams: mix(a.tableParams!, b.tableParams!),
    layers: mix(a.layers, b.layers),
    heads: mix(a.heads, b.heads),
    kvHeads: 8,
    headDim: 128,
  }
}

/** Accepts a preset id or a size such as "13b". */
export function findModel(id: string): ModelSpec | undefined {
  const preset = MODELS.find((m) => m.id === id)
  if (preset) return preset
  const size = /^(\d+(?:\.\d+)?)b(?:-custom)?$/.exec(id)?.[1]
  if (size === undefined || Number(size) <= 0) return undefined
  return customModel(Number(size))
}
