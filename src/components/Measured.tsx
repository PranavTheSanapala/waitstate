import { MEASURED, predictedMs } from '../engine/calibration'
import { findModel } from '../engine/models'
import { tokens } from '../format'

const ROWS = MEASURED.map((m) => {
  const predicted = predictedMs(m)
  return { ...m, name: findModel(m.model)!.name, predicted, off: predicted / m.ms - 1 }
})
const MOST = Math.max(...ROWS.flatMap((r) => [r.ms, r.predicted]))
/** The largest miss, rounded up to a whole percent. */
export const WORST_MISS = `${Math.ceil(Math.max(...ROWS.map((r) => Math.abs(r.off))) * 100)}%`

/** Published latencies beside what the engine says for the same setup. */
export function Measured() {
  return (
    <div>
      <div className="mb-5 flex flex-wrap gap-x-6 gap-y-1">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-ink" />Measured</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-work" />Estimated</span>
        <span className="text-soft">Milliseconds per token, one user</span>
      </div>
      <div className="grid gap-4">
        {ROWS.map((r) => (
          <div key={`${r.model}-${r.context}`} className="grid grid-cols-[minmax(0,1fr)_4rem] gap-x-4 gap-y-1.5 sm:grid-cols-[12rem_minmax(0,1fr)_4rem]">
            <div className="max-sm:col-span-2">{r.name}<span className="block text-sm text-soft">{tokens(r.context)}-token chat</span></div>
            <div>
              {([[r.ms, 'text-ink'], [r.predicted, 'text-work']] as const).map(([ms, color]) => (
                <div key={color} className="mb-1 flex items-center">
                  <div className="min-w-0 flex-1"><div className={`slats h-4 ${color}`} style={{ width: `${(ms / MOST) * 100}%` }} /></div>
                  <span className="mono w-11 text-right">{ms.toFixed(1)}</span>
                </div>
              ))}
            </div>
            <span className="mono self-center text-right text-soft">{r.off < 0 ? '−' : '+'}{Math.abs(r.off * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}
