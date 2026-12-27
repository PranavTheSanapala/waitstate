import { MEASURED, MEASURED_BATCHES, MEASURED_LLAMA_CPP, predictedBatchMs, predictedLlamaCpp, predictedMs } from '../engine/calibration'
import { findHardware } from '../engine/hardware'
import { findModel } from '../engine/models'
import { QUANT_LABEL, tokens } from '../format'

interface Row { name: string; note: string; ms: number; predicted: number }

/** One user, and part of what the model was tuned on. */
export const FITTED: Row[] = MEASURED.map((m) => ({ name: findModel(m.model)!.name, note: `${tokens(m.context)}-token chat`, ms: m.ms, predicted: predictedMs(m) }))
/** A model the tuning never saw, from one user to a full batch. */
export const HELD_OUT: Row[] = MEASURED_BATCHES.filter((p) => p.model.id === 'qwen3-8b')
  .map((p) => ({ name: p.users === 1 ? '1 user' : `${p.users} users`, note: '', ms: p.ms, predicted: predictedBatchMs(p) }))

const DESKTOP_POINTS = MEASURED_LLAMA_CPP.filter((p) => p.gpu !== 'h100')
const missed = (p: (typeof DESKTOP_POINTS)[number]) => Math.abs(p.tokensPerSecond / predictedLlamaCpp(p) - 1)
/** Chips at home: the worst result for each chip and format, so the chart flatters nobody. */
export const DESKTOP: Row[] = DESKTOP_POINTS
  .filter((p) => DESKTOP_POINTS.every((q) => q.gpu !== p.gpu || q.quant !== p.quant || missed(q) <= missed(p)))
  .map((p) => ({
    name: `${findHardware(p.gpu)!.shortName}, ${QUANT_LABEL[p.quant]}`, note: `${p.model.name}, ${tokens(p.context)}-token chat`,
    ms: 1000 / p.tokensPerSecond, predicted: 1000 / predictedLlamaCpp(p),
  }))
/** The largest share of the measured time that a 4-bit estimate leaves out. */
export const DESKTOP_INT4_MISS = `${Math.ceil(Math.max(...DESKTOP_POINTS.filter((p) => p.quant === 'fp4').map(missed)) * 100)}%`

const off = (r: Row) => r.predicted / r.ms - 1
/** The largest miss, rounded up to a whole percent. */
export const missOf = (rows: Row[]) => `${Math.ceil(Math.max(...rows.map((r) => Math.abs(off(r)))) * 100)}%`

/** Published latencies beside what the engine says for the same setup. */
export function Measured({ rows }: { rows: Row[] }) {
  const most = Math.max(...rows.flatMap((r) => [r.ms, r.predicted]))
  return (
    <div>
      <div className="mb-5 flex flex-wrap gap-x-6 gap-y-1">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-ink" />Measured</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-work" />Estimated</span>
        <span className="text-soft">Milliseconds per token</span>
      </div>
      <div className="grid gap-4">
        {rows.map((r) => (
          <div key={r.name + r.note} className="grid grid-cols-[minmax(0,1fr)_4rem] gap-x-4 gap-y-1.5 sm:grid-cols-[12rem_minmax(0,1fr)_4rem]">
            <div className="max-sm:col-span-2">{r.name}<span className="block text-sm text-soft">{r.note}</span></div>
            <div>
              {([[r.ms, 'text-ink'], [r.predicted, 'text-work']] as const).map(([ms, color]) => (
                <div key={color} className="mb-1 flex items-center">
                  <div className="min-w-0 flex-1"><div className={`slats h-4 ${color}`} style={{ width: `${(ms / most) * 100}%` }} /></div>
                  <span className="mono w-11 text-right">{ms.toFixed(1)}</span>
                </div>
              ))}
            </div>
            <span className="mono self-center text-right text-soft">{off(r) < 0 ? '−' : '+'}{Math.abs(off(r) * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}
