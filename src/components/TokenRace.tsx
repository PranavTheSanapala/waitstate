import { useEffect, useMemo, useRef, useState } from 'react'
import { HARDWARE } from '../engine/hardware'
import { num, seconds } from '../format'
import { useOnScreen, useStill } from '../motion'
import { evaluate, parseScenario } from '../state/scenario'
import { ScenarioLink, Segment } from './bits'

const PROMPT = 'Why does my cat knock things off the table?'
const ANSWER = `Mostly because it works. A cat learns that a glass sliding towards the edge makes you look up, stand up and say its name, and that is a very good deal for one paw. There is some hunting in it too. Cats test small objects by batting them, the same way they check whether a mouse is still in play, and a pen that rolls is far more interesting than a pen that sits still. Paws are also sensitive, so a tap tells the cat a lot about what something is made of. If it happens near dinner time, take it as a reminder. To cut it down, play with the cat before you sit down to work, put a few toys on the floor that are allowed to be hit, and try not to react when something falls. Give it a week or two. And until then, keep your coffee in a mug with a lid, because you are not going to win this one by explaining it.`

/** English averages about four characters per token. */
const CHARS_PER_TOKEN = 4
const TOKENS = Math.ceil(ANSWER.length / CHARS_PER_TOKEN)
const MODELS = [['8b', 'Llama 8B'], ['70b', 'Llama 70B']] as const
const PLACES = ['1st', '2nd', '3rd']

/** A stopwatch keeps one unit while it runs, so the digits don't jump about. */
const clock = (s: number, total: number) => (total >= 1 ? `${s.toFixed(1)} s` : `${Math.round(s * 1000)} ms`)

export function TokenRace() {
  const [model, setModel] = useState<'8b' | '70b'>('70b')
  const [chips, setChips] = useState(['h100', 'rubin', 'groq-rack'])
  const [run, setRun] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const still = useStill()
  const box = useRef<HTMLDivElement>(null)
  const seen = useOnScreen(box, 0.6)
  const scenario = useMemo(() => parseScenario(`?model=${model}&quant=fp8&gpu=${chips[0]}&vs=${chips[1]},${chips[2]}&batch=1&ctx=4096`), [model, chips])
  const lanes = useMemo(() => evaluate(scenario).map((r) => ({ r, total: r.estimate.fits ? TOKENS / r.estimate.tokensPerSecondPerUser : Infinity })), [scenario])
  const finite = lanes.map((l) => l.total).filter(Number.isFinite)
  const longest = finite.length ? Math.max(...finite) : 0
  const replay = () => setRun((n) => n + 1)

  // The first run waits until the cards can be seen.
  useEffect(() => { if (seen) setRun((n) => n || 1) }, [seen])

  useEffect(() => {
    if (run === 0) return
    if (still) {
      setElapsed(longest)
      return
    }
    let frame = 0
    // A short pause at zero, so the start isn't missed.
    const began = performance.now() + 500
    const step = (now: number) => {
      const t = Math.max(0, (now - began) / 1000)
      setElapsed(Math.min(t, longest))
      if (t < longest) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [run, longest, still])

  return (
    <div ref={box}>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <p className="rounded-[10px] rounded-bl-none bg-mist px-4 py-2.5">{PROMPT}</p>
        <div className="flex gap-2">
          <div className="w-52"><Segment name="race-model" legend="Model" options={MODELS} value={model} onChange={(m) => { setModel(m); replay() }} /></div>
          <button type="button" className="btn" onClick={replay}>Again</button>
        </div>
      </div>
      <div className="grid gap-3 lg:grid-cols-3">
        {lanes.map(({ r, total }, i) => {
          const fits = Number.isFinite(total)
          const done = fits && run > 0 && elapsed >= total
          const written = fits ? Math.min(ANSWER.length, Math.floor(elapsed * r.estimate.tokensPerSecondPerUser) * CHARS_PER_TOKEN) : 0
          const place = PLACES[lanes.filter((l) => l.total < total).length]
          return (
            <div key={i} className="overflow-hidden rounded-[10px] border border-line">
              <div className="flex items-center gap-3 border-b border-line p-3 pl-5">
                <select className="control min-w-0 flex-1 border-0! pl-0! font-medium" aria-label={`Machine ${i + 1}`} value={chips[i]}
                  onChange={(ev) => { setChips(chips.map((c, j) => (j === i ? ev.target.value : c))); replay() }}>
                  {HARDWARE.map((h) => <option key={h.id} value={h.id} disabled={chips.includes(h.id) && chips[i] !== h.id}>{h.name}</option>)}
                </select>
                <span className="mono pr-2 whitespace-nowrap text-soft">{fits ? `${num(r.estimate.tokensPerSecondPerUser)} tok/s` : ''}</span>
              </div>
              {fits ? (
                <>
                  <div className="flex items-baseline justify-between px-5 pt-4">
                    <span className={`num text-[44px] ${done ? 'text-work' : ''}`} aria-hidden="true">{clock(Math.min(elapsed, total), total)}</span>
                    <span className="sr-only">Finishes in {seconds(total)}, {place}</span>
                    {done && <span className="enter text-soft" aria-hidden="true">{place}</span>}
                  </div>
                  {/* A short window on the last lines, so all three stay in view. */}
                  <div className="mt-3 flex h-[118px] flex-col justify-end overflow-hidden px-5 [mask-image:linear-gradient(transparent,#000_14px)] lg:h-[190px]" aria-hidden="true">
                    <p className="mb-auto pt-2 text-[15px] leading-[1.55]">
                      {ANSWER.slice(0, written)}
                      {!done && <span className="ml-px inline-block h-[1.05em] w-[7px] translate-y-[2px] bg-work" />}
                    </p>
                  </div>
                  <div className="mt-4 h-1 bg-mist"><div className="h-full bg-work" style={{ width: `${Math.min(1, elapsed / total) * 100}%` }} /></div>
                </>
              ) : (
                <p className="p-5 text-soft">{r.hardware.shortName} is too small for this model. It would take {r.estimate.unitsNeeded} of them.</p>
              )}
            </div>
          )
        })}
      </div>
      <p className="mt-4 text-sm text-soft">
        About {TOKENS} tokens, one user, FP8, at estimated speeds. The words are ours, not a model’s.
        {lanes.map(({ r }) => r.hardware.chipsPerUnit > 1 && ` ${r.label} is ${r.hardware.chipsPerUnit} chips.`)}{' '}
        <ScenarioLink scenario={scenario} className="link">Open in the simulator</ScenarioLink>
      </p>
    </div>
  )
}
