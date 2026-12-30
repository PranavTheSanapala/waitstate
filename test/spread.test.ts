import { describe, expect, it } from 'vitest'
import { MEASURED_LLAMA_CPP, predictedLlamaCpp, RTX4090_2025_SOURCE, RTX5090_OS_SOURCE } from '../src/engine/calibration'
import { gain, impliedLayerSeconds, ONE_CHANGE, RTX_5090_TESTERS, SMALL_MODEL, WINDOWS_TO_LINUX } from '../src/engine/spread'

const micro = (seconds: number) => seconds * 1e6
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

describe('the same RTX 5090 in different PCs', () => {
  it('splits six testers into three slow ones and three fast ones', () => {
    const cost = RTX_5090_TESTERS.map((t) => micro(t.layerSeconds))
    expect(cost).toHaveLength(6)
    for (const c of cost.slice(0, 3)) expect(c).toBeGreaterThan(40)
    for (const c of cost.slice(3)) expect(c).toBeLessThan(30)
  })

  // A slower memory would cost a 32B model four times what it costs an 8B. This does not.
  it('costs the slow ones the same per layer, whatever the size of the model', () => {
    const slow = [...RTX_5090_TESTERS.slice(0, 3).flatMap((t) => t.points), SMALL_MODEL[1]!]
    expect(new Set(slow.map((p) => p.model.id)).size).toBe(6)
    const cost = slow.map((p) => micro(impliedLayerSeconds(p)))
    expect(Math.max(...cost) - Math.min(...cost)).toBeLessThan(8)
  })

  // So the processor alone does not explain it: this tester used the same model of processor for both cards.
  it('is not seen on the 4090 of a tester whose 5090 is slow', () => {
    const short = MEASURED_LLAMA_CPP.filter((p) => p.source === RTX4090_2025_SOURCE && !p.model.moe && p.context === 4096)
    expect(short).toHaveLength(3)
    expect(Math.abs(mean(short.map((p) => predictedLlamaCpp(p) / p.tokensPerSecond)) - 1)).toBeLessThan(0.05)
    expect(micro(mean(short.map(impliedLayerSeconds)))).toBeLessThan(35)
  })
})

it('lists what one change is worth, largest first, and only another app is worth more than the gap', () => {
  const gains = ONE_CHANGE.map(gain)
  expect(gains).toEqual([...gains].sort((a, b) => b - a))
  // Two people, the same card, model and file.
  const gap = 300.4 / 248.57 - 1
  const larger = ONE_CHANGE.filter((c) => gain(c) > gap)
  expect(larger.map((c) => c.source)).toEqual([RTX5090_OS_SOURCE, RTX5090_OS_SOURCE])
})

it('finds little between Windows and Linux on one PC once nothing else uses the card', () => {
  expect(gain(WINDOWS_TO_LINUX)).toBeLessThan(0.06)
})
