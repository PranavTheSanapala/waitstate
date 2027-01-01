import { describe, expect, it } from 'vitest'
import { MEASURED_BATCHES, MEASURED_FULL_LOAD, MEASURED_LLAMA_CPP, MEASURED_SERVERS } from '../src/engine/calibration'
import { estimateDecode, type Workload } from '../src/engine/decode'
import { findHardware, HARDWARE } from '../src/engine/hardware'
import { findModel, MODELS } from '../src/engine/models'
import { LEAST_MISS, speedRange } from '../src/engine/range'

const setup = (patch: Partial<Workload> & { model?: Workload['model'] } = {}): Workload => ({
  model: findModel('8b')!, quant: 'fp16', hardware: findHardware('h100')!, units: 1, users: 1, context: 4096, ...patch,
})
const width = (w: Workload) => {
  const r = speedRange(w)!
  return r.high / r.low
}

describe('the likely range', () => {
  it('always holds the estimate, and is never narrower than the least miss', () => {
    for (const model of MODELS) for (const hardware of HARDWARE) for (const quant of ['fp16', 'fp8', 'fp4'] as const) for (const units of [1, hardware.maxUnits]) {
      const w = setup({ model, hardware, quant, units })
      const speed = estimateDecode(w).tokensPerSecondPerUser
      const r = speedRange(w)!
      expect(r.low).toBeLessThanOrEqual(speed * (1 - LEAST_MISS))
      expect(r.high).toBeGreaterThanOrEqual(speed * (1 + LEAST_MISS))
    }
  })

  // Rules pick which results count, so a bad rule would leave one of them outside.
  it.each(MEASURED_LLAMA_CPP)('holds $model.name $quant on $hardware.shortName at $context tokens', (p) => {
    const r = speedRange(setup({ model: p.model, quant: p.quant, hardware: p.hardware, context: p.context, bytesPerParam: p.bytesPerParam }))!
    expect(p.tokensPerSecond).toBeGreaterThanOrEqual(r.low * 0.9999)
    expect(p.tokensPerSecond).toBeLessThanOrEqual(r.high * 1.0001)
  })

  it.each(MEASURED_BATCHES)('holds $model.name on $units H100s with $users users', (p) => {
    const r = speedRange(setup({ model: p.model, units: p.units, users: p.users, context: 256 }))!
    expect(1000 / p.ms).toBeGreaterThanOrEqual(r.low * 0.9999)
    expect(1000 / p.ms).toBeLessThanOrEqual(r.high * 1.0001)
  })

  it.each(MEASURED_SERVERS)('holds $model.name $quant on $hardware.shortName with $users users', (p) => {
    const r = speedRange(setup({ model: p.model, quant: p.quant, hardware: p.hardware, units: p.units ?? 1, users: p.users, context: p.context, format: p.format }))!
    expect(1000 / p.ms).toBeGreaterThanOrEqual(r.low * 0.9999)
    expect(1000 / p.ms).toBeLessThanOrEqual(r.high * 1.0001)
  })

  it('is narrow only where the checks are strong', () => {
    const best = width(setup())
    // It was under 1.12 until the RTX PRO 6000, 6% faster than its data sheet allows.
    expect(best).toBeLessThan(1.14)
    expect(width(setup({ units: 4 }))).toBeGreaterThan(best)
    expect(width(setup({ model: findModel('30b-a3b')! }))).toBeGreaterThan(best)
    expect(width(setup({ model: findModel('30b-a3b')!, hardware: findHardware('m4max')! }))).toBeGreaterThan(best)
    expect(width(setup({ quant: 'fp4', hardware: findHardware('rtx4090')! }))).toBeGreaterThan(best)
  })

  it('judges a home chip in 8 bits by home chips only, and a server by servers only', () => {
    const home = speedRange(setup({ quant: 'fp8', hardware: findHardware('rtx4090')! }))!
    const dense = MEASURED_LLAMA_CPP.filter((p) => p.quant === 'fp8' && !p.model.moe)
    expect(home.results).toBe(dense.length)
    const servers = MEASURED_SERVERS.filter((p) => p.quant === 'fp8' && !p.model.moe).length + MEASURED_FULL_LOAD.filter((p) => p.quant === 'fp8').length
    expect(speedRange(setup({ quant: 'fp8' }))!.results).toBe(servers)
  })

  it('judges a mixture of experts on a server without the results from home', () => {
    const model = findModel('30b-a3b')!
    const server = speedRange(setup({ model }))!
    const home = speedRange(setup({ model, quant: 'fp4', hardware: findHardware('rtx5090')! }))!
    // One RTX 5090 ran it 57% faster than we say. No server did anything like that.
    expect(home.high / estimateDecode(setup({ model, quant: 'fp4', hardware: findHardware('rtx5090')! })).tokensPerSecondPerUser).toBeGreaterThan(1.5)
    expect(server.high / estimateDecode(setup({ model })).tokensPerSecondPerUser).toBeLessThan(1.3)
  })

  it('trusts a mixture of experts more for one user than for a group', () => {
    const model = findModel('30b-a3b')!
    expect(width(setup({ model }))).toBeLessThan(1.4)
    expect(width(setup({ model, users: 16 }))).toBeGreaterThan(width(setup({ model })) * 1.2)
  })

  it('is widest, and says so, for a chip nobody has checked', () => {
    const r = speedRange(setup({ hardware: findHardware('mi355x')! }))!
    expect(r.basis).toBe('unchecked')
    expect(r.high / r.low).toBeGreaterThan(2)
  })

  it('stays silent when the user picks the efficiency', () => {
    expect(speedRange(setup({ efficiency: 0.6 }))).toBeNull()
  })
})
