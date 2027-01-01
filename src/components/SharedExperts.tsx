import { EXPERT_COUNTS, shareOfExperts, type ExpertCount } from '../engine/experts'

const GROUP = 16
const ROWS: readonly ExpertCount[] = Object.values(EXPERT_COUNTS)

/** Share of a model's specialists that 16 people need for one word each: counted, and if picks were even. */
export function SharedExperts() {
  return (
    <div>
      <h3 className="mb-5">Specialists that {GROUP} people need at once</h3>
      <div className="mb-5 flex flex-wrap gap-x-6 gap-y-1">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-ink" />Counted</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-wait" />If picks were random</span>
      </div>
      <ul className="grid gap-4">
        {ROWS.map((c) => {
          const bars = [[c.counted[GROUP]!, 'text-ink'], [c.experts * shareOfExperts({ experts: c.experts, perToken: c.perToken }, GROUP), 'text-wait']] as const
          return (
            <li key={c.model + c.text} className="grid gap-x-4 gap-y-1.5 sm:grid-cols-[12rem_minmax(0,1fr)]">
              <div>{c.model}<span className="block text-sm text-soft">{c.text === 'chats' ? 'Everyday chats' : 'Random words'}, {c.experts} a layer</span></div>
              <div>
                {bars.map(([n, color]) => (
                  <div key={color} className="mb-1 flex items-center">
                    <div className="min-w-0 flex-1"><div className={`slats h-4 ${color}`} style={{ width: `${(n / c.experts) * 100}%` }} /></div>
                    <span className="mono w-11 text-right">{Math.round(n)}</span>
                  </div>
                ))}
              </div>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
