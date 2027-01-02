import { estimateDecode, type CardSharing, type DecodeEstimate, type Workload } from '../engine/decode'
import { firstTokenSeconds } from '../engine/firstToken'
import { findHardware, isDesktop, type HardwareSpec, type Precision } from '../engine/hardware'
import { findModel } from '../engine/models'
import { firstTokenRange } from '../engine/promptCalibration'
import { speedRange, type SpeedRange } from '../engine/range'

export interface Rig {
  hardwareId: string
  units: number
}

export interface Scenario {
  modelId: string
  quant: Precision
  /** The first rig is the main one; the others are there to compare. */
  rigs: Rig[]
  users: number
  context: number
  /** Null means the calibrated value for the model. */
  efficiency: number | null
  /** How several cards at home share the model. Servers ignore it. */
  sharing: CardSharing
}

/** Whether the way cards share a model makes a difference to this rig. */
export const canShare = (r: Rig): boolean => r.units > 1 && isDesktop(findHardware(r.hardwareId)!)

export const MAX_RIGS = 3
export const MAX_USERS = 1024
export const CONTEXT_STEPS = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] as const

export const DEFAULT_SCENARIO: Scenario = {
  modelId: '8b',
  quant: 'fp8',
  rigs: [{ hardwareId: 'h100', units: 1 }],
  users: 1,
  context: 4096,
  efficiency: null,
  sharing: 'turns',
}

const QUANT_ALIASES: Record<string, Precision> = {
  fp16: 'fp16', bf16: 'fp16', fp8: 'fp8', int8: 'fp8', fp4: 'fp4', int4: 'fp4',
}

const clampInt = (raw: string | null, min: number, max: number, fallback: number): number => {
  if (raw === null || raw.trim() === '') return fallback
  const n = Math.round(Number(raw))
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback
}

/** "h100" or "2x-h100". */
function parseRig(raw: string): Rig | null {
  const match = /^(?:(\d+)x-)?(.+)$/.exec(raw.trim().toLowerCase())
  const hw = findHardware(match?.[2] ?? '')
  return hw ? { hardwareId: hw.id, units: clampInt(match?.[1] ?? null, 1, hw.maxUnits, 1) } : null
}

const formatRig = (r: Rig): string => (r.units > 1 ? `${r.units}x-${r.hardwareId}` : r.hardwareId)

/** Reads a shared link. Anything missing or invalid falls back to the default. */
export function parseScenario(search: string): Scenario {
  const q = new URLSearchParams(search)
  const d = DEFAULT_SCENARIO
  const modelId = q.get('model')?.toLowerCase() ?? ''
  const main = parseRig(q.get('gpu') ?? '') ?? d.rigs[0]!
  const others = (q.get('vs') ?? '').split(',').map(parseRig).filter((r): r is Rig => r !== null)
  const eff = Number(q.get('eff'))
  return {
    modelId: findModel(modelId)?.id ?? d.modelId,
    quant: QUANT_ALIASES[q.get('quant')?.toLowerCase() ?? ''] ?? d.quant,
    rigs: [main, ...others].slice(0, MAX_RIGS),
    users: clampInt(q.get('batch'), 1, MAX_USERS, d.users),
    context: clampInt(q.get('ctx'), 0, 131072, d.context),
    efficiency: eff >= 0.1 && eff <= 1 ? eff : null,
    sharing: q.get('split')?.toLowerCase() === 'together' ? 'together' : d.sharing,
  }
}

export function formatScenario(s: Scenario): string {
  const q = new URLSearchParams({ model: s.modelId, quant: s.quant === 'fp4' ? 'int4' : s.quant })
  q.set('gpu', formatRig(s.rigs[0]!))
  q.set('batch', String(s.users))
  q.set('ctx', String(s.context))
  if (s.efficiency !== null) q.set('eff', String(s.efficiency))
  if (s.sharing === 'together' && s.rigs.some(canShare)) q.set('split', 'together')
  const others = s.rigs.slice(1).map(formatRig).join(',')
  // Commas are legal in a query and far easier to read than %2C.
  return `?${q}${others ? `&vs=${others}` : ''}`
}

export interface RigResult {
  rig: Rig
  hardware: HardwareSpec
  workload: Workload
  estimate: DecodeEstimate
  /** Null when the user chose the efficiency. */
  range: SpeedRange | null
  /** The wait before the first word. Null with an empty chat, where there is nothing to read. */
  firstToken: { seconds: number; range: { low: number; high: number } | null } | null
  label: string
}

export function evaluate(s: Scenario): RigResult[] {
  const model = findModel(s.modelId)!
  return s.rigs.map((rig) => {
    const hardware = findHardware(rig.hardwareId)!
    const workload: Workload = {
      model, hardware, quant: s.quant, units: rig.units, users: s.users, context: s.context,
      efficiency: s.efficiency ?? undefined, sharing: s.sharing,
    }
    const label = rig.units > 1 ? `${rig.units} × ${hardware.shortName}` : hardware.shortName
    const firstToken = s.context > 0 ? { seconds: firstTokenSeconds(workload), range: firstTokenRange(workload) } : null
    return { rig, hardware, workload, estimate: estimateDecode(workload), range: speedRange(workload), firstToken, label }
  })
}
