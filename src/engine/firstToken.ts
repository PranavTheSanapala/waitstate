import {
  COMPUTE_EFFICIENCY, estimateDecode, flopsPerToken, kvBytesPerToken, takesTurns, weightTraffic, type Workload,
} from './decode'
import { computePrecision, isDesktop, type HardwareSpec } from './hardware'
import type { ModelSpec } from './models'

/**
 * The wait before the first word. All tokens of a chat can be read at once, so unlike writing it is
 * mostly calculation: two operations per weight, plus every token looking back at those before it.
 * These figures say how many seconds of the chip's rated compute one operation really takes.
 */
export interface PromptCost {
  weights: number
  attention: number
}

/** vLLM in 16 and 8 bits: the share of compute that decode.ts already uses. Nothing fitted here. */
const SERVER: PromptCost = { weights: 1 / COMPUTE_EFFICIENCY, attention: 1 / COMPUTE_EFFICIENCY }
/**
 * Chips with 4-bit units rate them at twice their 8-bit speed, and prompts don't get near that.
 * Fitted to one result, Qwen3.8 27B on an RTX PRO 6000.
 */
export const FOUR_BIT_PROMPT_EFFICIENCY = 0.45
/** llama.cpp on a GeForce: 20 dense results from one tester with an RTX 4090 and a 5090. */
const GEFORCE: PromptCost = { weights: 1.7, attention: 3 }
/** Routing tokens to experts in llama.cpp costs a GeForce most of its speed. Seven results, same tester. */
const GEFORCE_MOE: PromptCost = { weights: 7, attention: 3 }
/** Weights from an M4 Max with short prompts, attention from how an M2 Ultra slows down in long chats. */
const MAC: PromptCost = { weights: 1.5, attention: 2 }

/**
 * Receiving a request, splitting it into tokens and sending the first one back. From Spheron's tests
 * that repeat one prompt, so the chip has read it already: the wait, less one step, is 3 to 11 ms
 * for models of 1.5B and 8B on the chips we list.
 */
export const REQUEST_SECONDS = 8e-3

/** llama.cpp reads a prompt in pieces of this many tokens. */
const PIECE = 512
/** Two cards working together read a prompt 1.32 times as fast as one, with a 32B and with a 70B. One tester. */
export const TOGETHER_PROMPT_GAIN = 1.32
/**
 * Share of the ideal gain that cards taking turns reach on a prompt. One tester's RTX 4090s get
 * 0.7 to 0.8 of it and the same tester's 3090s 0.1 to 0.4, so this lies between them.
 */
export const TURNS_PROMPT_SHARE = 0.6

/**
 * How much faster several cards at home read a prompt than one. Cards taking turns gain here,
 * though not when writing: while the second works on one piece, the first starts on the next.
 * More than two cards working together have no usable test, so they get no more than two do.
 */
export function promptGain(w: Pick<Workload, 'hardware' | 'units' | 'sharing'>, tokens: number): number {
  if (w.units === 1) return 1
  if (!takesTurns(w)) return TOGETHER_PROMPT_GAIN
  const pieces = Math.ceil(tokens / PIECE)
  return 1 + TURNS_PROMPT_SHARE * ((pieces * w.units) / (pieces + w.units - 1) - 1)
}

export function promptCost(hw: HardwareSpec, model: ModelSpec, fourBit: boolean): PromptCost {
  if (!isDesktop(hw)) return fourBit ? { weights: 1 / FOUR_BIT_PROMPT_EFFICIENCY, attention: 1 / FOUR_BIT_PROMPT_EFFICIENCY } : SERVER
  if (hw.memoryKind === 'unified') return MAC
  return model.moe ? GEFORCE_MOE : GEFORCE
}

/** Time to calculate `tokens` more tokens of a chat that already holds `before`. */
export function promptSeconds(w: Pick<Workload, 'model' | 'hardware' | 'quant' | 'units' | 'format' | 'sharing'>, tokens: number, before = 0): number {
  const { model, hardware: hw } = w
  // llama.cpp calculates in 16 bits whatever the file holds, and so does any AWQ model.
  const precision = isDesktop(hw) || (w.quant === 'fp4' && w.format === 'awq') ? 'fp16' : computePrecision(hw, w.quant)
  const cost = promptCost(hw, model, precision === 'fp4')
  const weights = flopsPerToken(model, 0)
  const attention = flopsPerToken(model, before + tokens / 2) - weights
  const chips = isDesktop(hw) ? promptGain(w, tokens) : hw.chipsPerUnit * w.units
  return (tokens * (weights * cost.weights + attention * cost.attention)) / (hw.flops[precision]! * chips)
}

/**
 * Seconds from sending a chat of `context` tokens to its first new token, with nothing of it kept
 * from before. The other users go on writing meanwhile, so the prompt shares a step with theirs.
 */
export function firstTokenSeconds(w: Workload): number {
  const { model, hardware: hw, context, users } = w
  const others = users - 1
  const step = estimateDecode(w)
  // A prompt needs nearly all experts of a mixture, where one new token needs a few.
  const pipeline = hw.sharding === 'pipeline'
  const read = weightTraffic(w, context + others).read + (pipeline ? 0 : others * kvBytesPerToken(model) * context)
  const memory = read / (hw.bandwidth * (pipeline || takesTurns(w) ? 1 : hw.chipsPerUnit * w.units) * step.efficiency)
  const writing = step.computeSeconds * (others / users)
  return (isDesktop(hw) ? 0 : REQUEST_SECONDS) + memory + step.overheadSeconds + writing + promptSeconds(w, context)
}
