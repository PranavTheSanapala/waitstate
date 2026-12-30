import { estimateDecode, type FOUR_BIT_BYTES } from './decode'
import { findHardware } from './hardware'
import { findModel } from './models'

/**
 * Sizes of model files that people download for servers, to check the sizes the engine
 * works out. None are fitted: a format's own definition and the model's config decide them.
 * Read from the file lists on Hugging Face on 2026-12-30, some through copies saved since October.
 */
export interface PublishedFile {
  model: string
  format: keyof typeof FOUR_BIT_BYTES | 'fp8'
  gigabytes: number
  source: string
}

const HF = 'https://huggingface.co/'

export const PUBLISHED_FILES: readonly PublishedFile[] = [
  { model: '8b', format: 'nvfp4', gigabytes: 6.03, source: `${HF}dropbox-dash/Llama-3.1-8B-Instruct_nvfp4_weights_calib_demo/tree/main` },
  { model: '14b', format: 'nvfp4', gigabytes: 10.55, source: `${HF}nvidia/Qwen3-14B-NVFP4/tree/main` },
  { model: '70b', format: 'nvfp4', gigabytes: 42.7, source: `${HF}nvidia/Llama-3.3-70B-Instruct-FP4/tree/main` },
  { model: '405b', format: 'nvfp4', gigabytes: 234, source: `${HF}nvidia/Llama-3.1-405B-Instruct-NVFP4/tree/main` },
  // A coding model with the same config as the Qwen3 30B-A3B on the site.
  { model: '30b-a3b', format: 'nvfp4', gigabytes: 18.11, source: `${HF}ThakiCloud/Qwen3-Coder-30B-A3B-NVFP4` },
  { model: '70b', format: 'mxfp4', gigabytes: 40.6, source: `${HF}amd/Llama-3.3-70B-Instruct-MXFP4-Preview/tree/main` },
  { model: '32b', format: 'awq', gigabytes: 19.33, source: `${HF}Qwen/Qwen3-32B-AWQ/tree/main` },
  { model: '70b', format: 'awq', gigabytes: 39.77, source: `${HF}PatronusAI/Llama-3.1-70B-Instruct-AWQ-INT4/tree/main` },
  { model: '70b', format: 'fp8', gigabytes: 72.65, source: `${HF}nm-testing/Llama-3.3-70B-Instruct-FP8-dynamic/tree/main` },
]

/** A chip that people run each format on. */
const CHIP: Record<PublishedFile['format'], string> = { nvfp4: 'b200', mxfp4: 'mi355x', awq: 'h100', fp8: 'h100' }

/** What the engine says the weights of the same model and format take, in GB. */
export const predictedGigabytes = ({ model, format }: PublishedFile): number =>
  estimateDecode({
    model: findModel(model)!, hardware: findHardware(CHIP[format])!, quant: format === 'fp8' ? 'fp8' : 'fp4', units: 1, users: 1, context: 0,
  }).weightBytes / 1e9
