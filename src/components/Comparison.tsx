import { num, percent, seconds, spec } from '../format'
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
              <div>{r.label}</div>
              {e.fits ? (
                <div className="flex items-center gap-4">
                  <div className="min-w-0 flex-1"><div className="slats bar h-7 min-w-1.5" style={{ color: COLORS[i], width: `${(e.tokensPerSecondPerUser / best) * 100}%` }} /></div>
                  <span className="num w-32 whitespace-nowrap text-2xl"><Tween value={e.tokensPerSecondPerUser} format={num} /> <span className="text-base tracking-normal text-soft">tok/s</span></span>
                </div>
              ) : (
                <div className="text-warn">Doesn’t fit. It needs {e.unitsNeeded} of them.</div>
              )}
            </div>
          )
        })}
      </div>}
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Every machine in numbers">
        <table className="w-full min-w-[900px] border-collapse text-left tabular-nums">
          <thead>
            <tr className="border-b border-line align-bottom">
              {['Hardware', 'Memory', 'Bandwidth', 'Most users', 'Likely tok/s each', 'First word', 'Total tok/s', 'Waiting', 'Limited by', 'Balance point'].map((h) => (
                <th key={h} scope="col" className="mono py-2 pr-4 font-normal text-soft">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {results.map((r, i) => {
              const e = r.estimate
              const chips = r.hardware.chipsPerUnit * r.rig.units
              return (
                <tr key={i} className="border-b border-line">
                  <th scope="row" className="py-3 pr-4 font-medium">{r.label}</th>
                  <td className="py-3 pr-4">{spec(r.hardware.memoryBytes * chips)}</td>
                  <td className="py-3 pr-4">{spec(r.hardware.bandwidth * chips)}/s</td>
                  <td className="py-3 pr-4">{e.maxUsers === Infinity ? 'No limit' : num(e.maxUsers)}</td>
                  <td className="py-3 pr-4 whitespace-nowrap">{e.fits && r.range ? `${num(r.range.low)} to ${num(r.range.high)}` : '–'}</td>
                  <td className="py-3 pr-4 whitespace-nowrap">{e.fits && r.firstToken ? seconds(r.firstToken.seconds) : '–'}</td>
                  <td className="py-3 pr-4">{e.fits ? num(e.tokensPerSecondTotal) : '–'}</td>
                  <td className="py-3 pr-4">{e.fits ? percent(1 - e.computingShare) : '–'}</td>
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
