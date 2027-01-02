import { describe, expect, it } from 'vitest'
import { MEASURED_SHARED_CARDS } from '../src/engine/calibration'
import { estimateDecode, type Workload } from '../src/engine/decode'
import { firstTokenSeconds, promptGain } from '../src/engine/firstToken'
import { findHardware } from '../src/engine/hardware'
import { findModel } from '../src/engine/models'
import { speedRange } from '../src/engine/range'

const rig = (patch: Partial<Workload> = {}): Workload => ({
  model: findModel('8b')!, quant: 'fp4', hardware: findHardware('rtx4090')!, units: 2, users: 1, context: 4096, ...patch,
})
const speed = (patch?: Partial<Workload>) => estimateDecode(rig(patch)).tokensPerSecondPerUser

describe('several cards at home', () => {
  it('take turns unless told otherwise, so more of them write no faster', () => {
    expect(speed()).toBe(speed({ units: 1 }))
    expect(speed({ units: 8, users: 16 })).toBe(speed({ units: 1, users: 16 }))
    expect(estimateDecode(rig()).usableBytes).toBe(2 * estimateDecode(rig({ units: 1 })).usableBytes)
  })

  it('each sit idle while another one works', () => {
    expect(estimateDecode(rig({ units: 4 })).computingShare).toBeCloseTo(estimateDecode(rig({ units: 1 })).computingShare / 4, 9)
  })

  it('write faster together, most of all with a big model', () => {
    const gain = (id: string) => speed({ model: findModel(id)!, sharing: 'together' }) / speed({ model: findModel(id)! })
    expect(gain('8b')).toBeGreaterThan(1)
    expect(gain('32b')).toBeGreaterThan(gain('8b'))
    expect(gain('70b')).toBeLessThan(2)
  })

  it('does not touch servers, which always work together', () => {
    const h100 = { hardware: findHardware('h100')!, quant: 'fp8' as const }
    expect(speed({ ...h100, sharing: 'turns' })).toBe(speed({ ...h100, sharing: 'together' }))
  })

  // Measured on one card and on several, by the sources in firstToken.ts.
  it.each([
    ['two 4090s, 1,024 tokens', 2, 1024, 8545 / 6898.71], ['two 4090s, 8,192 tokens', 2, 8192, 6895.68 / 4039.68],
    ['two 3090s, 1,024 tokens', 2, 1024, 4004.14 / 3865.39], ['two 3090s, 8,192 tokens', 2, 8192, 3433.59 / 2527.4],
    ['four 4090s, 8,192 tokens', 4, 8192, 10993.75 / 4039.68], ['four 3090s, 8,192 tokens', 4, 8192, 4913.4 / 2527.4],
  ])('read a prompt faster in turns: %s', (_, units, tokens, measured) => {
    const gain = promptGain(rig({ units }), tokens)
    expect(gain / measured).toBeGreaterThan(0.85)
    expect(gain / measured).toBeLessThan(1.3)
  })

  it('wait less for the first word than one card does', () => {
    for (const sharing of ['turns', 'together'] as const) expect(firstTokenSeconds(rig({ sharing }))).toBeLessThan(firstTokenSeconds(rig({ units: 1 })))
  })
})

describe('published results on several cards', () => {
  it.each(MEASURED_SHARED_CARDS)('$units x $hardware.shortName $sharing, $model.name $quant at $context tokens', (p) => {
    const r = speedRange({ ...p, users: 1 })!
    expect(p.tokensPerSecond).toBeGreaterThanOrEqual(r.low * 0.9999)
    expect(p.tokensPerSecond).toBeLessThanOrEqual(r.high * 1.0001)
  })
})
