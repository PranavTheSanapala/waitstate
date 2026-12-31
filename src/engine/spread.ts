import {
  GEFORCE_2026_SOURCE, GEFORCE_LONG_SOURCE, LLAMA_CUDA_SOURCE, MEASURED_LLAMA_CPP, RTX5090_OS_SOURCE, RTX5090_SOURCE,
  predictedLlamaCpp, type LlamaCppPoint,
} from './calibration'
import { layerSeconds } from './decode'
import { findHardware } from './hardware'

/** Why two PCs with the same card run at different speeds. Nothing here changes an estimate. */

export const WSL_SOURCE = 'https://hwbusters.com/systems/rtx-5090-rtx-5080-ubuntu-windows-ai-rendering-workstation/4/'
export const PROCESSOR_SOURCE = 'https://www.pugetsystems.com/labs/articles/effects-of-cpu-speed-on-gpu-inference-in-llama-cpp/'

/** One tester, one card, one thing changed. */
export interface OneChange {
  change: string
  setup: string
  source: string
  /** Tokens per second before and after. */
  slow: number
  fast: number
}

export const ONE_CHANGE: readonly OneChange[] = [
  // One PC within one hour: Ollama 0.34 on Windows 11, driver 616.64. The app was a chat client, first while
  // it streamed text and then with nothing going on. Passes per second, so tokens without drafting.
  { change: 'Closing an app that is drawing', setup: 'RTX 5090, 27B, Windows', source: RTX5090_OS_SOURCE, slow: 47.5, fast: 76.7 },
  { change: 'Closing the same app when idle', setup: 'RTX 5090, 27B, Windows', source: RTX5090_OS_SOURCE, slow: 55.4, fast: 76.7 },
  // The Windows side ran vLLM inside WSL, so it says nothing about a native Windows build.
  { change: 'Windows (WSL) to Ubuntu', setup: 'RTX 5090, 27B, vLLM', source: WSL_SOURCE, slow: 48.43, fast: 55.76 },
  { change: 'Closing apps that use the GPU', setup: 'RTX 3060, 7B, in WSL', source: LLAMA_CUDA_SOURCE, slow: 67.27, fast: 75.58 },
  { change: 'Power limit, 250 to 390 W', setup: 'RTX 3090, 7B', source: LLAMA_CUDA_SOURCE, slow: 138.34, fast: 155.36 },
  { change: 'A newer llama.cpp', setup: 'RTX 5090, 8B', source: GEFORCE_LONG_SOURCE, slow: 217.98, fast: 228.93 },
  { change: 'Flash attention on', setup: 'RTX 5090, 7B', source: LLAMA_CUDA_SOURCE, slow: 239.62, fast: 248.57 },
  { change: 'Power limit, 400 to 600 W', setup: 'RTX 5090, 7B', source: LLAMA_CUDA_SOURCE, slow: 245.02, fast: 248.57 },
]

/**
 * The same PC and file with that app closed, then started from Ubuntu. Not in the list above:
 * the program changed as well, from Ollama 0.34 to llama-server b10809.
 */
export const WINDOWS_TO_LINUX = { slow: 76.7, fast: 80.8, source: RTX5090_OS_SOURCE }

export const gain = ({ slow, fast }: Pick<OneChange, 'slow' | 'fast'>): number => fast / slow - 1

/**
 * The fixed time per layer that would make the estimate match a result exactly.
 * It blames the whole miss on that one figure, so compare it only between results.
 */
export const impliedLayerSeconds = (p: LlamaCppPoint): number =>
  layerSeconds(p.hardware, p.model, p.quant) + (1 / p.tokensPerSecond - 1 / predictedLlamaCpp(p)) / p.model.layers

/** Longest chat counted as short. In longer ones the cost of the cache blurs the picture. */
const SHORT_CHAT = 4096

/** Short chats with dense models on an RTX 5090, one entry per tester, slowest first. */
export const RTX_5090_TESTERS: readonly { points: readonly LlamaCppPoint[]; layerSeconds: number }[] = (() => {
  const short = MEASURED_LLAMA_CPP.filter((p) => p.hardware.id === 'rtx5090' && !p.model.moe && p.context <= SHORT_CHAT)
  // Two people posted in one discussion, so there each result is a tester of its own.
  const shared = short.filter((p) => p.source === LLAMA_CUDA_SOURCE).map((p) => [p])
  const own = [RTX5090_SOURCE, GEFORCE_LONG_SOURCE, GEFORCE_2026_SOURCE, RTX5090_OS_SOURCE].map((source) => short.filter((p) => p.source === source))
  return [...shared, ...own]
    .map((points) => ({ points, layerSeconds: points.reduce((sum, p) => sum + impliedLayerSeconds(p), 0) / points.length }))
    .sort((a, b) => b.layerSeconds - a.layerSeconds)
})()

/** Llama 3.2 1B in Q4_0 from the same tests as the 8B in GEFORCE_LONG_SOURCE: small enough for the fixed cost to be half the time. */
export const SMALL_MODEL: readonly LlamaCppPoint[] = [{ gpu: 'rtx4090', speed: 779.35 }, { gpu: 'rtx5090', speed: 865.38 }].map(({ gpu, speed }) => ({
  model: { id: 'llama32-1b', name: 'Llama 3.2 1B', totalParams: 1.236e9, activeParams: 1.236e9, layers: 16, heads: 32, kvHeads: 8, headDim: 64 },
  quant: 'fp4', hardware: findHardware(gpu)!, context: 64, tokensPerSecond: speed, source: GEFORCE_LONG_SOURCE, fitted: false,
  bytesPerParam: (3.56 * 2 ** 30) / 6.74e9,
}))
