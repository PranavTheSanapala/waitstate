import { gain, ONE_CHANGE } from '../engine/spread'
import { Out } from './bits'

const MOST = Math.max(...ONE_CHANGE.map(gain))

/** What one change did to the speed of one card, from people who tested both ways. */
export function OneChanges() {
  return (
    <div>
      <h3 className="mb-5">Speed gained from one change</h3>
      <ul className="grid gap-4">
        {ONE_CHANGE.map((c) => (
          <li key={c.change} className="grid grid-cols-[minmax(0,1fr)_3.5rem] items-center gap-x-4 gap-y-1.5 sm:grid-cols-[15rem_minmax(0,1fr)_3.5rem]">
            <div className="max-sm:col-span-2">
              {c.change}
              <span className="block text-sm text-soft">{c.setup}. <Out href={c.source}>{Math.round(c.slow)} to {Math.round(c.fast)} tok/s</Out></span>
            </div>
            <div className="slats h-4 text-work" style={{ width: `${(gain(c) / MOST) * 100}%` }} aria-hidden="true" />
            <span className="mono text-right">+{Math.round(gain(c) * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
