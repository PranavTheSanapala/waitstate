import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { prefersStill, useOnScreen } from '../motion'
import { num, seconds } from '../format'
import { evaluate, parseScenario } from '../state/scenario'
import { ScenarioLink, Segment } from './bits'

const PASSAGE = `A language model writes one token at a time, and every token costs a full read of the model. The chip pulls billions of weights out of memory, multiplies them by what it has so far, and keeps a single word fragment. Then it throws the weights away and starts again. The multiplying is quick. The reading is not. That is why a chip with twice the arithmetic can write at exactly the same speed, and why a chip with faster memory can feel like a different product. Quantization helps because smaller weights arrive sooner. Serving many people at once helps because one read is shared by all of them. Putting memory on the chip itself helps most of all, but only a little fits there, so it takes hundreds of chips to hold one large model.`

/** English averages about four characters per token. */
const CHARS_PER_TOKEN = 4
const TOKENS = Math.ceil(PASSAGE.length / CHARS_PER_TOKEN)

const MODELS = [['8b', 'Llama 8B'], ['70b', 'Llama 70B']] as const

export function TokenRace() {
  const [model, setModel] = useState<'8b' | '70b'>('70b')
  const [run, setRun] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const box = useRef<HTMLDivElement>(null)
  const seen = useOnScreen(box)
  const started = useRef(false)
  const scenario = useMemo(() => parseScenario(`?model=${model}&quant=fp8&gpu=h100&vs=rubin,groq-rack&batch=1&ctx=1024`), [model])
  const lanes = useMemo(() => evaluate(scenario).map((r) => ({ r, rate: r.estimate.tokensPerSecondPerUser })), [scenario])
  const longest = Math.max(...lanes.map((l) => TOKENS / l.rate))

  const replay = useCallback(() => setRun((n) => n + 1), [])
  useEffect(() => {
    if (seen && !started.current) {
      started.current = true
      replay()
    }
  }, [seen, replay])

  useEffect(() => {
    if (run === 0) return
    if (prefersStill()) {
      setElapsed(longest)
      return
    }
    let frame = 0
    const began = performance.now()
    const step = (now: number) => {
      const t = Math.max(0, (now - began) / 1000)
      setElapsed(Math.min(t, longest))
      if (t < longest) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [run, longest])

  return (
    <div ref={box}>
      <div className="mb-5 flex flex-wrap items-center gap-3">
        <div className="w-full max-w-72">
          <Segment name="race-model" legend="Model" options={MODELS} value={model} onChange={(m) => { setModel(m); replay() }} />
        </div>
        <button type="button" className="btn" onClick={replay}>Run it again</button>
      </div>
      <div className="grid gap-4 lg:grid-cols-3">
        {lanes.map(({ r, rate }) => {
          const total = TOKENS / rate
          const done = elapsed >= total
          const written = Math.min(PASSAGE.length, Math.floor(elapsed * rate) * CHARS_PER_TOKEN)
          return (
            <div key={r.label} className="on-panel flex flex-col overflow-hidden rounded-[14px]">
              <div className="flex items-baseline justify-between gap-3 px-5 pt-5">
                <h3>{r.label}</h3>
                <span className="text-soft"><span className="big text-2xl text-ink">{num(rate)}</span> tok/s</span>
              </div>
              {/* Wide screens lay out the whole passage, so the box never changes height.
                  Phones get a short window on its last lines, so all three stay in view. */}
              <div className="mt-3 flex-1 px-5 max-lg:flex max-lg:h-28 max-lg:flex-none max-lg:flex-col max-lg:justify-end max-lg:overflow-hidden" aria-hidden="true">
                <p className="text-[14px] leading-relaxed max-lg:mb-auto">
                  {PASSAGE.slice(0, written)}
                  {!done && run > 0 && <span className="ml-px inline-block h-[1.05em] w-[3px] translate-y-[2px] bg-lit" />}
                  <span className="opacity-0 max-lg:hidden">{PASSAGE.slice(written)}</span>
                </p>
              </div>
              <div className="mt-4 h-1.5 bg-raised"><div className="h-full bg-lit" style={{ width: `${Math.min(1, elapsed / total) * 100}%` }} /></div>
              <div className="px-5 py-3 text-soft">{done ? 'Finished' : 'Finishes'} in {seconds(total)}</div>
            </div>
          )
        })}
      </div>
      <p className="mt-4 text-soft">
        About {TOKENS} tokens. The Groq column is a rack of 256 chips; the others are single GPUs.{' '}
        <ScenarioLink scenario={scenario} className="link">Open this comparison in the simulator</ScenarioLink>
      </p>
    </div>
  )
}
