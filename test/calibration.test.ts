import { describe, expect, it } from 'vitest'
import {
  GEFORCE_LONG_SOURCE, LLAMA_CUDA_SOURCE, MEASURED, MEASURED_BATCHES, MEASURED_FULL_LOAD, MEASURED_LLAMA_CPP, MEASURED_SERVERS, RTX5090_OS_SOURCE,
  predictedBatchMs, predictedFullLoad, predictedLlamaCpp, predictedMs, predictedServerMs,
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

describe('vLLM on rented servers', () => {
  const name = '$model.name $quant on $hardware.shortName with $users users'
  const ratio = (p: (typeof MEASURED_SERVERS)[number]) => predictedServerMs(p) / p.ms

  it.each(MEASURED_SERVERS.filter((p) => p.fitted))(`${name}, fitted`, (p) => {
    expect(miss(ratio(p), 1)).toBeLessThan(0.08)
  })

  const dense = MEASURED_SERVERS.filter((p) => !p.fitted && !p.model.moe)
  const onPro = (p: (typeof MEASURED_SERVERS)[number]) => p.hardware.id === 'rtxpro6000'

  it.each(dense.filter((p) => p.quant !== 'fp4' && !onPro(p)))(`${name}, left out of the fit`, (p) => {
    expect(miss(ratio(p), 1)).toBeLessThan(0.07)
  })

  // Two testers and three formats, all slow by about the same. The edition they rent may have faster memory.
  it.each(dense.filter(onPro))(`${name}, 4 to 9%% too slow`, (p) => {
    expect(ratio(p)).toBeGreaterThan(1.03)
    expect(ratio(p)).toBeLessThan(1.09)
  })

  const experts = MEASURED_SERVERS.filter((p) => p.model.moe)
  it.each(experts.filter((p) => p.users === 1))(`${name}, never fitted`, (p) => {
    // 4 bits on an H100 are too fast here as well.
    expect(miss(ratio(p), 1)).toBeLessThan(p.quant === 'fp4' && !onPro(p) ? 0.2 : 0.09)
  })
  it.each(experts.filter((p) => p.users > 1))(`${name}, roughly`, (p) => {
    // Popular experts are shared more than we assume, so we are too slow.
    expect(miss(ratio(p), 1)).toBeLessThan(0.48)
  })

  // Known to be too fast. One tester is not enough to correct it, but the range has to show it.
  it('writes 4 bits on an H100 up to 37% too fast', () => {
    const speedups = dense.filter((p) => p.quant === 'fp4' && !onPro(p)).map((p) => 1 / ratio(p) - 1)
    expect(speedups).toHaveLength(2)
    for (const s of speedups) {
      expect(s).toBeGreaterThan(0.2)
      expect(s).toBeLessThan(0.37)
    }
  })
})

describe('one user with llama.cpp', () => {
  const name = '$model.name $quant on $hardware.shortName at $context tokens'
  const home = MEASURED_LLAMA_CPP.filter((p) => isDesktop(p.hardware))
  const ratio = (p: (typeof home)[number]) => predictedLlamaCpp(p) / p.tokensPerSecond

  it.each(home.filter((p) => p.fitted))(`${name}, fitted`, (p) => {
    expect(miss(ratio(p), 1)).toBeLessThan(p.hardware.memoryKind === 'gddr' ? 0.17 : 0.03)
  })

  it.each(home.filter((p) => !p.fitted && !p.model.moe))(`${name}, left out of the fit`, (p) => {
    // The largest are 4 bits on a 4090 in 2024, and on a 5090 that ran slower than others did.
    expect(miss(ratio(p), 1)).toBeLessThan(p.hardware.shortName.startsWith('M4') ? 0.07 : p.hardware.id === 'm2ultra' ? 0.16 : 0.27)
  })

  // It was 9% until a third tester's RTX 5090 turned out as slow as the slowest (see spread.ts).
  it('is within 11% on average of recent GeForce results left out of the fit', () => {
    const recent = home.filter((p) => [GEFORCE_LONG_SOURCE, LLAMA_CUDA_SOURCE].includes(p.source))
    expect(recent).toHaveLength(11)
    expect(recent.reduce((sum, p) => sum + miss(ratio(p), 1), 0) / recent.length).toBeLessThan(0.11)
  })

  // Neither tester alone should decide it, so the fit has to run slow for one and fast for the other.
  it('sits between the two testers of an RTX 5090', () => {
    const misses = home.filter((p) => p.fitted && p.hardware.id === 'rtx5090').map((p) => ratio(p) - 1)
    expect(Math.max(...misses)).toBeGreaterThan(0.05)
    expect(Math.min(...misses)).toBeLessThan(-0.05)
  })

  it.each(home.filter((p) => p.model.moe))(`${name}, roughly`, (p) => {
    // From an empty chat on a 5090 we are far too slow, and in long chats on another one too fast.
    expect(miss(ratio(p), 1)).toBeLessThan(p.source === RTX5090_OS_SOURCE ? 0.37 : 0.32)
  })

  it('is within 2% of a 27B model on the one RTX 5090 whose system and driver are known', () => {
    const p = home.find((q) => q.source === RTX5090_OS_SOURCE && !q.model.moe)!
    expect(miss(ratio(p), 1)).toBeLessThan(0.02)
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
  it('is slower on an H100 than the server software we assume there', () => {
    const p = MEASURED_LLAMA_CPP.find((q) => q.hardware.id === 'h100')!
    expect(ratio(p)).toBeGreaterThan(1.15)
    expect(ratio(p)).toBeLessThan(1.3)
  })
})

it('puts a 31B model on Groq LPUs near the 3,431 tok/s Artificial Analysis measured', () => {
  // Not used in the fit. Gemma 4 31B ran with attention on GPUs, so the cache is left out.
  // https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark
  const r = estimateDecode({ model: findModel('31b')!, quant: 'fp8', hardware: findHardware('groq-rack')!, units: 1, users: 1, context: 0 })
  expect(r.tokensPerSecondPerUser / 3431).toBeGreaterThan(0.75)
  expect(r.tokensPerSecondPerUser / 3431).toBeLessThan(1.25)
})
