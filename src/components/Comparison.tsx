import { num, percent, spec } from '../format'
import { Tween } from './bits'
import type { RigResult } from '../state/scenario'

const COLORS = ['var(--rig-1)', 'var(--rig-2)', 'var(--rig-3)']

export function Comparison({ results }: { results: RigResult[] }) {
  const best = Math.max(...results.map((r) => (r.estimate.fits ? r.estimate.tokensPerSecondPerUser : 0)))
  return (
    <div className="grid gap-8">
      {results.length > 1 && <div className="grid gap-4">
        {results.map((r, i) => {
          const e = r.estimate
          return (
            <div key={i} className="grid items-center gap-x-4 gap-y-1 sm:grid-cols-[8rem_minmax(0,1fr)]">
              <div className="font-semibold">{r.label}</div>
              {e.fits ? (
                <div className="flex items-center gap-4">
                  <div className="slats h-10 min-w-1.5" style={{ color: COLORS[i], width: `${(e.tokensPerSecondPerUser / best) * 66}%` }} />
                  <span className="big whitespace-nowrap text-3xl"><Tween value={e.tokensPerSecondPerUser} format={num} /> <span className="text-xl text-soft">tok/s</span></span>
                </div>
              ) : (
                <div className="text-warn">Doesn’t fit. It needs {e.unitsNeeded} of them.</div>
              )}
            </div>
          )
        })}
      </div>}
      <div className="overflow-x-auto">
        <table className="w-full min-w-[720px] border-collapse text-left tabular-nums">
          <thead>
            <tr className="border-b border-ink align-bottom">
              {['Hardware', 'Memory', 'Bandwidth', 'Most users', 'Total tok/s', 'Compute idle', 'Limited by', 'Balance point'].map((h) => (
                <th key={h} scope="col" className="py-2 pr-4 font-semibold">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {results.map((r, i) => {
              const e = r.estimate
              const chips = r.hardware.chipsPerUnit * r.rig.units
              return (
                <tr key={i} className="border-b border-line">
                  <th scope="row" className="py-3 pr-4 font-semibold">{r.label}</th>
                  <td className="py-3 pr-4">{spec(r.hardware.memoryBytes * chips)}</td>
                  <td className="py-3 pr-4">{spec(r.hardware.bandwidth * chips)}/s</td>
                  <td className="py-3 pr-4">{e.maxUsers === Infinity ? 'No limit' : num(e.maxUsers)}</td>
                  <td className="py-3 pr-4">{e.fits ? num(e.tokensPerSecondTotal) : '–'}</td>
                  <td className="py-3 pr-4">{e.fits ? percent(1 - e.computeUtilization) : '–'}</td>
                  <td className="py-3 pr-4">{e.fits ? (e.bound === 'memory' ? 'Memory' : 'Compute') : 'Capacity'}</td>
                  <td className="py-3 pr-4">{num(e.ridge)} ops/byte</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
