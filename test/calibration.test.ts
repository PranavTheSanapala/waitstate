import { describe, expect, it } from 'vitest'
import {
  MEASURED, MEASURED_BATCHES, MEASURED_FULL_LOAD, MEASURED_LLAMA_CPP,
  predictedBatchMs, predictedFullLoad, predictedLlamaCpp, predictedMs,
} from '../src/engine/calibration'
import { estimateDecode } from '../src/engine/decode'
import { findHardware } from '../src/engine/hardware'
import { findModel } from '../src/engine/models'

const miss = (predicted: number, measured: number) => Math.abs(predicted / measured - 1)

describe('one-user latency matches published H100 measurements', () => {
  it.each(MEASURED)('$model at $context tokens is about $ms ms', (point) => {
    expect(miss(predictedMs(point), point.ms)).toBeLessThan(0.05)
  })
})

describe('1 to 64 users on one H100', () => {
  const single = MEASURED_BATCHES.filter((p) => p.units === 1)

  it.each(single.filter((p) => !p.model.moe))('$model.name with $users users', (p) => {
    expect(miss(predictedBatchMs(p), p.ms)).toBeLessThan(0.05)
  })

  // Real users pick overlapping experts, so the middle of the range reads less than assumed.
  it.each(single.filter((p) => p.model.moe))('$model.name with $users users, roughly', (p) => {
    expect(miss(predictedBatchMs(p), p.ms)).toBeLessThan(0.3)
  })
})

it('four H100s sharing a model lose time swapping results', () => {
  const p = MEASURED_BATCHES.find((q) => q.units === 4)!
  expect(miss(predictedBatchMs(p), p.ms)).toBeLessThan(0.25)
})

describe('full load on NVIDIA servers, left out of the fit', () => {
  it.each(MEASURED_FULL_LOAD)('$model $quant on $units x $gpu', (p) => {
    expect(miss(predictedFullLoad(p), p.perGpu)).toBeLessThan(0.35)
  })
})

describe('desktop chips running llama.cpp, left out of the fit', () => {
  const name = '$model.name $quant on $gpu at $context tokens'

  it.each(MEASURED_LLAMA_CPP.filter((p) => p.quant === 'fp16'))(name, (p) => {
    expect(miss(predictedLlamaCpp(p), p.tokensPerSecond)).toBeLessThan(0.07)
  })

  // Always too fast in 4 and 8 bits. Recorded as it is, so a fix has something to beat.
  it.each(MEASURED_LLAMA_CPP.filter((p) => p.quant !== 'fp16'))(`${name}, too fast`, (p) => {
    const ratio = predictedLlamaCpp(p) / p.tokensPerSecond
    expect(ratio).toBeGreaterThan(1)
    expect(ratio).toBeLessThan(p.gpu === 'h100' ? 2 : 1.56)
  })
})

it('puts a 31B model on Groq LPUs near the 3,431 tok/s Artificial Analysis measured', () => {
  // Not used in the fit. Gemma 4 31B ran with attention on GPUs, so the cache is left out.
  // https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark
  const r = estimateDecode({ model: findModel('31b')!, quant: 'fp8', hardware: findHardware('groq-rack')!, units: 1, users: 1, context: 0 })
  expect(r.tokensPerSecondPerUser / 3431).toBeGreaterThan(0.75)
  expect(r.tokensPerSecondPerUser / 3431).toBeLessThan(1.25)
})
