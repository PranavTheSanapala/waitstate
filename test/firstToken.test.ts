import { describe, expect, it } from 'vitest'
import { estimateDecode, type Workload } from '../src/engine/decode'
import { firstTokenSeconds, promptSeconds } from '../src/engine/firstToken'
import { findHardware, HARDWARE } from '../src/engine/hardware'
import { findModel, MODELS } from '../src/engine/models'
import {
  firstTokenRange, MEASURED_FIRST_TOKEN, MEASURED_PROMPT_SPEED, predictedFirstTokenMs, predictedPromptSpeed,
} from '../src/engine/promptCalibration'

const setup = (patch: Partial<Workload> = {}): Workload => ({
  model: findModel('8b')!, quant: 'fp8', hardware: findHardware('h100')!, units: 1, users: 1, context: 4096, ...patch,
})
const wait = (patch: Partial<Workload> = {}) => firstTokenSeconds(setup(patch))

describe('time to the first token', () => {
  it('takes longer than writing one token, on every chip', () => {
    for (const model of MODELS) for (const hardware of HARDWARE) {
      const w = setup({ model, hardware })
      expect(firstTokenSeconds(w)).toBeGreaterThan(estimateDecode(w).stepSeconds)
    }
  })

  it('grows faster than the chat, because every token looks back at the ones before', () => {
    expect(wait({ context: 65536 })).toBeGreaterThan(2 * wait({ context: 32768 }))
  })

  it('reads a chat in two halves in the same time as in one go', () => {
    const whole = promptSeconds(setup(), 8192)
    expect(promptSeconds(setup(), 4096) + promptSeconds(setup(), 4096, 4096)).toBeCloseTo(whole, 10)
  })

  it('is longer while others are writing, and shorter on two chips for a long chat', () => {
    expect(wait({ users: 32 })).toBeGreaterThan(wait())
    expect(wait({ units: 2, context: 32768 })).toBeLessThan(wait({ context: 32768 }))
  })

  it('gains nothing from 4 bits on an H100, which has no units for them', () => {
    const model = findModel('70b')!
    const h100 = { model, units: 2, context: 32768 }
    expect(wait({ ...h100, quant: 'fp4' })).toBeGreaterThan(wait({ ...h100, quant: 'fp8' }))
  })
})

describe('first tokens against published results', () => {
  const servers = MEASURED_FIRST_TOKEN.filter((p) => p.hardware.id !== 'b200')
  it.each(servers.filter((p) => !p.model.moe))('$model.name $quant on $hardware.shortName is within 20%', (p) => {
    expect(Math.abs(predictedFirstTokenMs(p) / p.ms - 1)).toBeLessThan(0.2)
  })
  it.each(MEASURED_PROMPT_SPEED.filter((p) => p.fitted))('$model.name on $hardware.shortName after $before tokens is within 30%', (p) => {
    expect(Math.abs(predictedPromptSpeed(p) / p.tokensPerSecond - 1)).toBeLessThan(0.3)
  })
  // Known and published as a weak spot. If this starts to fail, the pages need new words.
  it('is far too fast on a B200 in 4 bits', () => {
    for (const p of MEASURED_FIRST_TOKEN.filter((q) => q.hardware.id === 'b200')) expect(p.ms / predictedFirstTokenMs(p)).toBeGreaterThan(2)
  })
})

describe('the likely wait', () => {
  it.each(MEASURED_FIRST_TOKEN)('holds $model.name $quant on $hardware.shortName at $context tokens', (p) => {
    const r = firstTokenRange(setup({ ...p }))!
    expect(p.ms / 1000).toBeGreaterThanOrEqual(r.low * 0.9999)
    expect(p.ms / 1000).toBeLessThanOrEqual(r.high * 1.0001)
  })
  it('is not shown when the user set the share of bandwidth', () => {
    expect(firstTokenRange(setup({ efficiency: 0.7 }))).toBeNull()
  })
})
