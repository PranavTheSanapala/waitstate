import { describe, expect, it } from 'vitest'
import {
  GEFORCE_2026_SOURCE, GEFORCE_LONG_SOURCE, MEASURED, MEASURED_BATCHES, MEASURED_FULL_LOAD, MEASURED_LLAMA_CPP,
  predictedBatchMs, predictedFullLoad, predictedLlamaCpp, predictedMs,
} from '../src/engine/calibration'
import { estimateDecode } from '../src/engine/decode'
import { findHardware, isDesktop } from '../src/engine/hardware'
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

describe('one user with llama.cpp', () => {
  const name = '$model.name $quant on $hardware.shortName at $context tokens'
  const home = MEASURED_LLAMA_CPP.filter((p) => isDesktop(p.hardware))
  const ratio = (p: (typeof home)[number]) => predictedLlamaCpp(p) / p.tokensPerSecond

  it.each(home.filter((p) => p.fitted))(`${name}, fitted`, (p) => {
    expect(miss(ratio(p), 1)).toBeLessThan(0.05)
  })

  it.each(home.filter((p) => !p.fitted && !p.model.moe))(`${name}, left out of the fit`, (p) => {
    // Current llama.cpp beats our estimate by more than older versions did.
    if ([GEFORCE_LONG_SOURCE, GEFORCE_2026_SOURCE].includes(p.source)) return expect(miss(ratio(p), 1)).toBeLessThan(0.22)
    expect(miss(ratio(p), 1)).toBeLessThan(p.hardware.shortName.startsWith('M4') ? 0.07 : 0.16)
  })

  it.each(home.filter((p) => p.model.moe))(`${name}, roughly`, (p) => {
    expect(miss(ratio(p), 1)).toBeLessThan(0.32)
  })

  // The offset of an M2 Ultra cancels out, so this tests the cost of reading the cache alone.
  it.each([['qwen25-7b', 0.03], ['30b-a3b', 0.06]])('slows %s down on a Mac as a chat grows to 32K tokens', (id, limit) => {
    const added = (speed: (p: (typeof home)[number]) => number) => {
      const [short, ...longer] = home.filter((p) => p.hardware.id === 'm2ultra' && p.model.id === id)
      return 1 / speed(longer.at(-1)!) - 1 / speed(short!)
    }
    expect(miss(added(predictedLlamaCpp), added((p) => p.tokensPerSecond))).toBeLessThan(limit)
  })

  // The site assumes server software on an H100. Recorded so that nobody expects this from llama.cpp.
  it('is far slower on an H100 than the server software we assume there', () => {
    const p = MEASURED_LLAMA_CPP.find((q) => q.hardware.id === 'h100')!
    expect(ratio(p)).toBeGreaterThan(1.5)
    expect(ratio(p)).toBeLessThan(2)
  })
})

it('puts a 31B model on Groq LPUs near the 3,431 tok/s Artificial Analysis measured', () => {
  // Not used in the fit. Gemma 4 31B ran with attention on GPUs, so the cache is left out.
  // https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark
  const r = estimateDecode({ model: findModel('31b')!, quant: 'fp8', hardware: findHardware('groq-rack')!, units: 1, users: 1, context: 0 })
  expect(r.tokensPerSecondPerUser / 3431).toBeGreaterThan(0.75)
  expect(r.tokensPerSecondPerUser / 3431).toBeLessThan(1.25)
})
