export type Precision = 'fp16' | 'fp8' | 'fp4'

export interface HardwareSpec {
  id: string
  name: string
  shortName: string
  memoryKind: 'hbm' | 'gddr' | 'unified' | 'sram'
  memoryLabel: string
  /** Per chip. Bytes, bytes per second, and dense operations per second (no sparsity). */
  memoryBytes: number
  bandwidth: number
  flops: Partial<Record<Precision, number>>
  /** Chips sold as one unit. A Groq LPX rack is 256; everything else is 1. */
  chipsPerUnit: number
  /**
   * How a model is split over chips.
   * - tensor: every chip works on every token, so bandwidth adds up for one user.
   * - pipeline: each chip holds some layers and tokens pass along the line, so one
   *   user only ever gets one chip's bandwidth while other users fill the rest.
   */
  sharding: 'tensor' | 'pipeline'
  maxUnits: number
  /** GDDR memory, but rented in servers and run with server software. */
  inServers?: true
  note?: string
  sources: { label: string; url: string }[]
}

const GB = 1e9
const TB = 1e12
const TFLOPS = 1e12
const PFLOPS = 1e15

const INFERENCEX = { label: 'InferenceX chip specs', url: 'https://inferencex.semianalysis.com/gpu-specs' }
const BLACKWELL_PDF = {
  label: 'NVIDIA RTX Blackwell whitepaper',
  url: 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf',
}

export const HARDWARE: readonly HardwareSpec[] = [
  {
    id: 'h100', name: 'NVIDIA H100 SXM', shortName: 'H100', memoryKind: 'hbm', memoryLabel: 'HBM3',
    memoryBytes: 80 * GB, bandwidth: 3.35 * TB,
    flops: { fp16: 989 * TFLOPS, fp8: 1979 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [{ label: 'NVIDIA H100', url: 'https://www.nvidia.com/en-us/data-center/h100.html' }, INFERENCEX],
  },
  {
    id: 'h200', name: 'NVIDIA H200 SXM', shortName: 'H200', memoryKind: 'hbm', memoryLabel: 'HBM3e',
    memoryBytes: 141 * GB, bandwidth: 4.8 * TB,
    flops: { fp16: 989 * TFLOPS, fp8: 1979 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [INFERENCEX],
  },
  {
    id: 'b200', name: 'NVIDIA B200 SXM', shortName: 'B200', memoryKind: 'hbm', memoryLabel: 'HBM3e',
    memoryBytes: 180 * GB, bandwidth: 8 * TB,
    flops: { fp16: 2250 * TFLOPS, fp8: 4500 * TFLOPS, fp4: 9000 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [INFERENCEX],
  },
  {
    id: 'rubin', name: 'NVIDIA Rubin', shortName: 'Rubin', memoryKind: 'hbm', memoryLabel: 'HBM4',
    memoryBytes: 288 * GB, bandwidth: 19.2 * TB,
    flops: { fp16: 4 * PFLOPS, fp8: 17.5 * PFLOPS, fp4: 50 * PFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    note: 'Uses the 19.2 TB/s production bandwidth that replaced the earlier 22 TB/s target. The 50 PFLOPS 4-bit figure is NVIDIA’s inference rating, which its spec table does not mark as dense.',
    sources: [
      { label: 'NVIDIA Vera Rubin NVL72', url: 'https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72' },
      { label: 'Revised bandwidth', url: 'https://wccftech.com/nvidia-official-statement-on-vera-rubin-spec-change/' },
    ],
  },
  {
    id: 'mi355x', name: 'AMD MI355X', shortName: 'MI355X', memoryKind: 'hbm', memoryLabel: 'HBM3e',
    memoryBytes: 288 * GB, bandwidth: 8 * TB,
    flops: { fp16: 2516 * TFLOPS, fp8: 5033 * TFLOPS, fp4: 10066 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [INFERENCEX],
  },
  {
    id: 'groq-rack', name: 'Groq 3 LPX rack', shortName: 'Groq rack', memoryKind: 'sram', memoryLabel: 'on-chip SRAM',
    memoryBytes: 0.5 * GB, bandwidth: 150 * TB,
    flops: { fp8: (315 * PFLOPS) / 256 },
    chipsPerUnit: 256, sharding: 'pipeline', maxUnits: 4,
    note: '256 chips of 500 MB each. One user’s token visits the chips in turn, so it moves at one chip’s 150 TB/s, not the rack’s 40 PB/s. Time to hop between chips is left out.',
    sources: [
      { label: 'NVIDIA Groq 3 LPX', url: 'https://www.nvidia.com/en-us/data-center/lpx' },
      { label: 'NVIDIA developer blog', url: 'https://developer.nvidia.com/blog/?p=114202' },
    ],
  },
  {
    id: 'rtxpro6000', name: 'NVIDIA RTX PRO 6000 Server Edition', shortName: 'RTX PRO 6000', memoryKind: 'gddr', memoryLabel: 'GDDR7',
    memoryBytes: 96 * GB, bandwidth: 1.597 * TB,
    flops: { fp16: 480 * TFLOPS, fp8: 960 * TFLOPS, fp4: 1920 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8, inServers: true,
    note: 'The Workstation Edition has 12% more bandwidth (1,792 GB/s). NVIDIA gives rounded compute figures that count skipped zeros. These are worked out from its 120 TFLOPS in FP32, in the ratio of the RTX 5090.',
    sources: [{ label: 'NVIDIA RTX PRO 6000', url: 'https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/' }],
  },
  {
    id: 'rtx5090', name: 'GeForce RTX 5090', shortName: 'RTX 5090', memoryKind: 'gddr', memoryLabel: 'GDDR7',
    memoryBytes: 32 * GB, bandwidth: 1.792 * TB,
    flops: { fp16: 419 * TFLOPS, fp8: 838 * TFLOPS, fp4: 1676 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [BLACKWELL_PDF],
  },
  {
    id: 'rtx4090', name: 'GeForce RTX 4090', shortName: 'RTX 4090', memoryKind: 'gddr', memoryLabel: 'GDDR6X',
    memoryBytes: 24 * GB, bandwidth: 1.008 * TB,
    flops: { fp16: 330.3 * TFLOPS, fp8: 660.6 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 8,
    sources: [BLACKWELL_PDF],
  },
  {
    id: 'm4max', name: 'Apple M4 Max', shortName: 'M4 Max', memoryKind: 'unified', memoryLabel: 'unified LPDDR5X',
    memoryBytes: 128 * GB, bandwidth: 0.546 * TB,
    flops: { fp16: 18 * TFLOPS },
    chipsPerUnit: 1, sharding: 'tensor', maxUnits: 1,
    note: 'The 40-core GPU version. Apple publishes no compute figure. 18 TFLOPS is a third-party FP32 number, used here for every precision.',
    sources: [
      { label: 'flopper.io spec sheet', url: 'https://flopper.io/gpu/apple-m4-max/spec-sheet' },
      { label: 'Tom’s Hardware (bandwidth)', url: 'https://www.tomshardware.com/desktops/exploring-apple-silicons-local-ai-performance-with-the-mac-studio-and-m4-max-m4-max-beats-gb10-and-strix-halo-in-decode-throughput-but-memory-bandwidth-isnt-everything' },
    ],
  },
]

/**
 * Chips people run at home, almost always with llama.cpp or something built on it.
 * Servers run vLLM or TensorRT-LLM, which spend less time between layers.
 */
export const isDesktop = (hw: HardwareSpec): boolean => !hw.inServers && (hw.memoryKind === 'gddr' || hw.memoryKind === 'unified')

export const findHardware = (id: string): HardwareSpec | undefined => HARDWARE.find((h) => h.id === id)

/**
 * The precision the chip actually computes in. Weights stored in 4 bits are
 * expanded to 8 or 16 bits on chips with no 4-bit units, so they save bandwidth
 * but gain no compute.
 */
export function computePrecision(hw: HardwareSpec, stored: Precision): Precision {
  const widening: Record<Precision, Precision[]> = {
    fp4: ['fp4', 'fp16', 'fp8'],
    fp8: ['fp8', 'fp16'],
    fp16: ['fp16', 'fp8'],
  }
  const found = widening[stored].find((p) => hw.flops[p] !== undefined)
  if (!found) throw new Error(`${hw.id} has no compute figure`)
  return found
}
