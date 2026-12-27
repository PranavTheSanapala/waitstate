import { useEffect, useState } from 'react'
import { useStill } from '../motion'

export interface StepItem { title: string; body: string }

/**
 * A list that walks through itself and drives the picture beside it. Choosing a
 * step, or pressing pause, stops the walk.
 */
export function useSteps(count: number, active: boolean, ms = 6500) {
  const [step, setStep] = useState(0)
  const still = useStill()
  const [wanted, setPlaying] = useState(true)
  const playing = wanted && !still
  useEffect(() => {
    if (!playing || !active) return
    const timer = setTimeout(() => setStep((s) => (s + 1) % count), ms)
    return () => clearTimeout(timer)
  }, [step, playing, active, count, ms])
  return { step, still, playing, moving: playing && active, ms, pick: (i: number) => { setStep(i); setPlaying(false) }, toggle: () => setPlaying((p) => !p) }
}

export function Steps({ items, state }: { items: readonly StepItem[]; state: ReturnType<typeof useSteps> }) {
  const { step, still, playing, moving, ms, pick, toggle } = state
  return (
    <div>
      <ol className="border-t border-line">
        {items.map((item, i) => (
          <li key={item.title} className="relative border-b border-line">
            <button type="button" aria-expanded={i === step} onClick={() => pick(i)}
              className={`block w-full py-4 text-left text-[21px] leading-tight tracking-[-.014em] transition-colors ${i === step ? '' : 'text-soft hover:text-ink'}`}>
              {item.title}
            </button>
            <div className="grid transition-[grid-template-rows] duration-500 ease-(--ease)" style={{ gridTemplateRows: i === step ? '1fr' : '0fr' }}>
              <div className="overflow-hidden" inert={i !== step}><p className="max-w-[46ch] pb-5 text-soft">{item.body}</p></div>
            </div>
            {i === step && moving && <span key={step} className="fill absolute -bottom-px left-0 h-px w-full bg-ink" style={{ animationDuration: `${ms}ms` }} />}
          </li>
        ))}
      </ol>
      {!still && <button type="button" className="mono mt-3 min-h-8 text-soft hover:text-ink" onClick={toggle}>{playing ? 'Pause' : 'Play'}</button>}
    </div>
  )
}
