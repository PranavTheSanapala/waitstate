import { estimateDecode } from './decode'
import { findHardware, type HardwareSpec } from './hardware'
import { findModel } from './models'

/**
 * One-user decode latency measured with vLLM in BF16 on an H100 NVL (94 GB,
 * 3.9 TB/s): "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper".
 * The engine's efficiency was fitted to these points, so agreeing with them shows
 * a good fit; it is not an independent validation.
 */
export const MEASURED_SOURCE = 'https://arxiv.org/abs/2609.12923'

const H100_NVL: HardwareSpec = { ...findHardware('h100')!, id: 'h100-nvl', memoryBytes: 94e9, bandwidth: 3.9e12 }

export const MEASURED = [
  { model: '8b', context: 2048, ms: 5.27 },
  { model: '8b', context: 8190, ms: 5.5 },
  { model: '14b', context: 16384, ms: 10.1 },
  { model: '32b', context: 32768, ms: 22.91 },
  { model: '30b-a3b', context: 16384, ms: 5.32 },
] as const

export type Measured = (typeof MEASURED)[number]

export const predictedMs = ({ model, context }: Measured): number =>
  estimateDecode({ model: findModel(model)!, quant: 'fp16', hardware: H100_NVL, units: 1, users: 1, context }).stepSeconds * 1000
