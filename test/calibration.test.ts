import { describe, expect, it } from 'vitest'
import { estimateDecode } from '../src/engine/decode'
import { findHardware, type HardwareSpec } from '../src/engine/hardware'
import { findModel } from '../src/engine/models'

// One-user decode latency measured with vLLM in BF16 on an H100 NVL (94 GB,
// 3.9 TB/s): "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper",
// https://arxiv.org/abs/2609.12923. The engine's efficiency was fitted to these
// points, so this guards the fit; it is not an independent validation.
const h100Nvl: HardwareSpec = { ...findHardware('h100')!, id: 'h100-nvl', memoryBytes: 94e9, bandwidth: 3.9e12 }

const measured = [
  { model: '8b', context: 2048, ms: 5.27 },
  { model: '8b', context: 8190, ms: 5.5 },
  { model: '14b', context: 16384, ms: 10.1 },
  { model: '32b', context: 32768, ms: 22.91 },
  { model: '30b-a3b', context: 16384, ms: 5.32 },
]

describe('one-user latency matches published H100 measurements', () => {
  it.each(measured)('$model at $context tokens is about $ms ms', ({ model, context, ms }) => {
    const r = estimateDecode({ model: findModel(model)!, quant: 'fp16', hardware: h100Nvl, units: 1, users: 1, context })
    expect(Math.abs((r.stepSeconds * 1000) / ms - 1)).toBeLessThan(0.05)
  })
})

it('puts a 31B model on Groq LPUs near the 3,431 tok/s Artificial Analysis measured', () => {
  // Not used in the fit. Gemma 4 31B ran with attention on GPUs, so the cache is left out.
  // https://tomshardware.com/tech-industry/semiconductors/nvidia-presents-groq-3-lpx-architecture-and-unveils-its-first-third-party-inference-benchmark
  const r = estimateDecode({ model: findModel('31b')!, quant: 'fp8', hardware: findHardware('groq-rack')!, units: 1, users: 1, context: 0 })
  expect(r.tokensPerSecondPerUser / 3431).toBeGreaterThan(0.8)
  expect(r.tokensPerSecondPerUser / 3431).toBeLessThan(1.25)
})
