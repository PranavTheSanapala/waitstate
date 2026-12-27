import { describe, expect, it } from 'vitest'
import { MEASURED, predictedMs } from '../src/engine/calibration'
import { estimateDecode } from '../src/engine/decode'
import { findHardware } from '../src/engine/hardware'
import { findModel } from '../src/engine/models'

describe('one-user latency matches published H100 measurements', () => {
  it.each(MEASURED)('$model at $context tokens is about $ms ms', (point) => {
    expect(Math.abs(predictedMs(point) / point.ms - 1)).toBeLessThan(0.05)
  })
})

it('puts a 31B model on Groq LPUs near the 3,431 tok/s Artificial Analysis measured', () => {
  // Not used in the fit. Gemma 4 31B ran with attention on GPUs, so the cache is left out.
  // https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark
  const r = estimateDecode({ model: findModel('31b')!, quant: 'fp8', hardware: findHardware('groq-rack')!, units: 1, users: 1, context: 0 })
  expect(r.tokensPerSecondPerUser / 3431).toBeGreaterThan(0.8)
  expect(r.tokensPerSecondPerUser / 3431).toBeLessThan(1.25)
})
