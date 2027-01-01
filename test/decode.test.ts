import { describe, expect, it } from 'vitest'
import {
  BANDWIDTH_EFFICIENCY, calculationsPerWeight, computeBoundAt, DENSE_LAYER_SECONDS, SPLIT_LAYER_SECONDS,
  estimateDecode, kvBytesPerToken, paramsRead, WIDEN_SECONDS_PER_WEIGHT, type Workload,
} from '../src/engine/decode'
import { computePrecision, findHardware, HARDWARE } from '../src/engine/hardware'
import { customModel, findModel, MODELS } from '../src/engine/models'

const make = (over: Partial<Workload> = {}): Workload => ({
  model: findModel('8b')!, quant: 'fp16', hardware: findHardware('h100')!, units: 1, users: 1, context: 4096, ...over,
})

describe('memory', () => {
  it('refuses 70B in 16 bits on one H100 and says how many are needed', () => {
    const r = estimateDecode(make({ model: findModel('70b')! }))
    expect(r.weightBytes / 1e9).toBeCloseTo(141.2, 1)
    expect(r).toMatchObject({ fits: false, maxUsers: 0, unitsNeeded: 2 })
    expect(estimateDecode(make({ model: findModel('70b')!, units: 2 })).fits).toBe(true)
  })

  it('uses the published cache size per token', () => {
    expect(kvBytesPerToken(findModel('8b')!)).toBe(131_072)
    expect(kvBytesPerToken(findModel('32b')!)).toBe(262_144)
  })

  it('maxUsers is the last batch that fits', () => {
    const { maxUsers } = estimateDecode(make())
    expect(estimateDecode(make({ users: maxUsers })).fits).toBe(true)
    expect(estimateDecode(make({ users: maxUsers + 1 })).fits).toBe(false)
  })

  it('holds a 70B model on a 128 GB Groq rack in 8 bits but not in 16', () => {
    const rack = { model: findModel('70b')!, hardware: findHardware('groq-rack')!, context: 0 }
    expect(estimateDecode(make({ ...rack, quant: 'fp8' })).fits).toBe(true)
    expect(estimateDecode(make({ ...rack, quant: 'fp16' })).fits).toBe(false)
  })
})

describe('speed', () => {
  it('follows bandwidth / bytes for one user', () => {
    const r = estimateDecode(make({ context: 0 }))
    expect(r.memorySeconds).toBeCloseTo(16.06e9 / (3.35e12 * BANDWIDTH_EFFICIENCY), 9)
    expect(r.memorySeconds / r.stepSeconds).toBeGreaterThan(0.85)
    expect(r.bound).toBe('memory')
  })

  it('a step is made of reading, computing and a cost per layer', () => {
    const r = estimateDecode(make({ users: 32 }))
    expect(r.memorySeconds + r.computeSeconds + r.overheadSeconds).toBeCloseTo(r.stepSeconds, 12)
    expect(r.overheadSeconds).toBeCloseTo(32 * DENSE_LAYER_SECONDS, 12)
  })

  it('two chips are faster than one, but less than twice as fast', () => {
    const one = estimateDecode(make())
    const two = estimateDecode(make({ units: 2 }))
    expect(two.overheadSeconds - one.overheadSeconds).toBeCloseTo(32 * SPLIT_LAYER_SECONDS, 12)
    const gain = two.tokensPerSecondPerUser / one.tokensPerSecondPerUser
    expect(gain).toBeGreaterThan(1)
    expect(gain).toBeLessThan(1.7)
  })

  it('batching raises the total and never speeds up one user', () => {
    const one = estimateDecode(make())
    const many = estimateDecode(make({ users: 64 }))
    expect(many.tokensPerSecondTotal).toBeGreaterThan(one.tokensPerSecondTotal * 10)
    expect(many.tokensPerSecondPerUser).toBeLessThan(one.tokensPerSecondPerUser)
    expect(many.tokensPerSecondTotal).toBeCloseTo(many.tokensPerSecondPerUser * 64, 6)
  })

  it('gives one user on a Groq rack one chip of bandwidth, not 256', () => {
    const groq = make({ hardware: findHardware('groq-rack')!, quant: 'fp8', context: 0 })
    const one = estimateDecode(groq)
    expect(one.memorySeconds).toBeCloseTo(8.03e9 / (150e12 * BANDWIDTH_EFFICIENCY), 12)
    expect(one.overheadSeconds).toBe(0)
    const full = estimateDecode({ ...groq, users: 256 })
    expect(full.tokensPerSecondPerUser).toBeCloseTo(one.tokensPerSecondPerUser, 6)
    expect(full.tokensPerSecondTotal).toBeCloseTo(one.tokensPerSecondTotal * 256, 3)
  })

  it('reads more experts as users are added, up to the whole model', () => {
    const moe = findModel('30b-a3b')!
    expect(paramsRead(moe, 1)).toBeCloseTo(moe.activeParams, -3)
    expect(paramsRead(moe, 32)).toBeGreaterThan(paramsRead(moe, 1) * 5)
    // The least popular experts are picked last, so it gets close to all of them without an exact end.
    expect(paramsRead(moe, 100_000) / moe.totalParams).toBeGreaterThan(0.999)
    expect(paramsRead(moe, 100_000)).toBeLessThanOrEqual(moe.totalParams)
  })
})

it('takes an RTX PRO 6000 for a server chip, though it has the memory of a GeForce', () => {
  const pro = make({ hardware: findHardware('rtxpro6000')!, context: 32768 })
  const r = estimateDecode(pro)
  expect(r.overheadSeconds).toBeCloseTo(32 * DENSE_LAYER_SECONDS, 12)
  expect(r.memorySeconds * r.effectiveBandwidth).toBeCloseTo(r.weightReadBytes + r.kvBytesPerUser, 0)
})

describe('roofline', () => {
  it('matches intensity ~ 2 x batch / bytes per parameter with no cache', () => {
    expect(estimateDecode(make({ context: 0, users: 32 })).intensity).toBeCloseTo(32, 6)
    // Not 128: AWQ takes 4.16 bits per weight, and the output layer stays in 16.
    const table = 128256 * 4096
    const read = (8.03e9 - 2 * table) * (4.15625 / 8) + table * 2
    expect(estimateDecode(make({ context: 0, users: 32, quant: 'fp4' })).intensity).toBeCloseTo((64 * 8.03e9) / read, 6)
  })

  it('crosses over at the ridge without a cache, and never does at 4K context', () => {
    const w = make({ context: 0, efficiency: 1 })
    expect(estimateDecode(w).ridge).toBeCloseTo(295.2 * 0.8, 1)
    expect(computeBoundAt(w)).toBe(237)
    expect(computeBoundAt(make())).toBeNull()
  })

  it('never reports more than peak compute, on any hardware', () => {
    for (const hardware of HARDWARE)
      for (const model of MODELS)
        for (const quant of ['fp16', 'fp8', 'fp4'] as const)
          for (const users of [1, 7, 300, 512]) {
            const r = estimateDecode(make({ hardware, model, quant, users, context: 512 }))
            expect(r.computeUtilization).toBeGreaterThan(0)
            expect(r.computeUtilization).toBeLessThanOrEqual(1 + 1e-9)
          }
  })

  it('Rubin can do about 1,460 calculations per 4-bit weight delivered, scales included', () => {
    expect(calculationsPerWeight(findHardware('rubin')!, 'fp4')).toBeCloseTo((50e15 / 19.2e12) * (4.5 / 8), 6)
  })
})

it('falls back to 16-bit compute for 4-bit weights on chips without 4-bit units', () => {
  expect(computePrecision(findHardware('h100')!, 'fp4')).toBe('fp16')
  expect(computePrecision(findHardware('b200')!, 'fp4')).toBe('fp4')
  expect(computePrecision(findHardware('groq-rack')!, 'fp4')).toBe('fp8')
})

it('interpolates custom models between presets and clamps silly sizes', () => {
  const m = customModel(20)
  expect(m.layers).toBeGreaterThan(40)
  expect(m.layers).toBeLessThan(64)
  expect(customModel(1e9).totalParams).toBe(700e9)
  expect(findModel('0b')).toBeUndefined()
  expect(findModel('banana')).toBeUndefined()
})

describe('widening 4-bit weights', () => {
  const overhead = (gpu: string, quant: Workload['quant'], patch: Partial<Workload> = {}) =>
    estimateDecode(make({ hardware: findHardware(gpu)!, quant, ...patch })).overheadSeconds
  // The word table and the output layer stay in 16 bits.
  const cost = (8.03e9 - 2 * 128256 * 4096) * WIDEN_SECONDS_PER_WEIGHT

  it('costs time per weight on servers without 4-bit units, and only in 4 bits', () => {
    for (const gpu of ['h100', 'h200']) expect(overhead(gpu, 'fp4') - overhead(gpu, 'fp8')).toBeCloseTo(cost, 9)
    for (const gpu of ['b200', 'rubin', 'mi355x', 'rtxpro6000', 'groq-rack', 'rtx4090', 'm4max'])
      expect(overhead(gpu, 'fp4')).toBe(overhead(gpu, 'fp8'))
  })

  it('is shared by chips and does not grow with users', () => {
    expect(overhead('h100', 'fp4', { users: 32 })).toBeCloseTo(overhead('h100', 'fp4'), 12)
    expect(overhead('h100', 'fp4', { units: 2 }) - overhead('h100', 'fp8', { units: 2 })).toBeCloseTo(cost / 2, 9)
  })
})
