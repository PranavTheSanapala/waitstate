import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { Mark } from './brand/Mark'
import { Comparison } from './components/Comparison'
import { Controls } from './components/Controls'
import { Kitchen } from './components/Kitchen'
import { Method } from './components/Method'
import { Roofline } from './components/Roofline'
import { TimeWall } from './components/TimeWall'
import { calculationsPerWeight, computeBoundAt } from './engine/decode'
import { bytes, num, percent, QUANT_LABEL, tokens } from './format'
import { evaluate, formatScenario, parseScenario, type RigResult, type Scenario } from './state/scenario'
import { suggest } from './suggestions'

/** The verdict. Its key word is set wide, so the page shows waiting as a stretch. */
function headline({ estimate: e, label, workload, rig }: RigResult): ReactNode {
  const many = rig.units > 1
  if (!e.fits) {
    return e.maxUsers < 1
      ? <>{workload.model.name} <span className="wide">doesn’t fit</span> on {label}</>
      : <>{label} {many ? 'have' : 'has'} room for <span className="wide">{num(e.maxUsers)}</span> users, not {workload.users}</>
  }
  if (e.bound === 'compute') return <>{label} {many ? 'are' : 'is'} <span className="wide">flat out</span></>
  return <>{label} {many ? 'spend' : 'spends'} {percent(1 - e.computeUtilization)} of {many ? 'their' : 'its'} time <span className="wide">waiting</span></>
}

/** What the chart shows, in words: does adding users ever make compute the limit? */
function crossover(r: RigResult, s: Scenario): string {
  const { estimate: e, label } = r
  const at = computeBoundAt(r.workload)
  if (at === null) {
    return s.context === 0
      ? `However many users you add, ${label} stays limited by memory.`
      : `However many users you add, ${label} stays limited by memory. Users share the weights, but each one brings a ${tokens(s.context)}-token history that has to be read again for every token.`
  }
  if (at > e.maxUsers) {
    return `Compute would become the limit at ${num(at)} users, but memory runs out at ${num(e.maxUsers)}.`
  }
  return at <= 1 ? `Compute is the limit on ${label} from the first user.` : `From ${num(at)} users on, ${label} is limited by compute instead of memory.`
}

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div className="flex flex-col-reverse justify-end">
      <dt className="mt-2 max-w-[20ch] leading-snug text-soft">{label}</dt>
      <dd className="big text-[clamp(40px,5vw,68px)]">{value}</dd>
    </div>
  )
}

export function App() {
  const [scenario, setScenario] = useState<Scenario>(() => parseScenario(location.search))
  const [copied, setCopied] = useState<'no' | 'yes' | 'failed'>('no')
  const patch = useCallback((p: Partial<Scenario>) => setScenario((s) => ({ ...s, ...p })), [])
  const query = formatScenario(scenario)

  useEffect(() => {
    setCopied('no')
    // Browsers limit how often the address may change, so wait for sliders to settle.
    const timer = setTimeout(() => {
      try {
        history.replaceState(null, '', query)
      } catch {
        // Sandboxed frames refuse this; the Copy link button still works.
      }
    }, 200)
    return () => clearTimeout(timer)
  }, [query])

  useEffect(() => {
    const onPop = () => setScenario(parseScenario(location.search))
    addEventListener('popstate', onPop)
    return () => removeEventListener('popstate', onPop)
  }, [])

  const results = useMemo(() => evaluate(scenario), [scenario])
  const suggestions = useMemo(() => suggest(scenario), [scenario])
  const main = results[0]!
  const e = main.estimate
  const link = `${location.origin}${location.pathname}${query}`

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link)
      setCopied('yes')
    } catch {
      setCopied('failed')
    }
  }

  return (
    <>
      <header className="on-red grain">
        <div className="wrap flex flex-wrap items-center justify-between gap-3 pt-4">
          <span className="flex items-center gap-3">
            <Mark className="size-7" />
            <span className="big text-3xl">Waitstate</span>
          </span>
          <button type="button" className="btn btn-solid" onClick={copy}>
            <span aria-live="polite">{copied === 'yes' ? 'Link copied' : 'Copy link'}</span>
          </button>
          {copied === 'failed' && (
            <input className="control" readOnly aria-label="Link to this setup" value={link} onFocus={(ev) => ev.target.select()} />
          )}
        </div>
        <div className="wrap relative grid gap-x-12 gap-y-8 pt-8 lg:grid-cols-[340px_minmax(0,1fr)]">
          <div className="lg:order-2">
            <h1 className="max-w-[15ch] text-[clamp(46px,8.6vw,124px)]" aria-live="polite">{headline(main)}</h1>
            {e.fits ? (
              <dl className="mt-8 grid grid-cols-2 gap-x-8 gap-y-5 sm:grid-cols-3">
                <Stat value={num(e.tokensPerSecondPerUser)} label="tokens per second, each user" />
                <Stat value={num(e.tokensPerSecondTotal)} label="tokens per second, all users" />
                <Stat value={e.bound === 'memory' ? 'Memory' : 'Compute'} label={`is the limit (${e.bound}-bound)`} />
              </dl>
            ) : (
              <p className="mt-6 max-w-[60ch] text-lg">
                The weights take {bytes(e.weightBytes)} in {QUANT_LABEL[scenario.quant]}
                {scenario.context > 0 && <>, and each user’s {tokens(scenario.context)}-token history adds {bytes(e.kvBytesPerUser)}</>}.
                {' '}{main.label} {main.rig.units > 1 ? 'have' : 'has'} {bytes(e.usableBytes)} to give them, so there is no speed to show.
              </p>
            )}
            {suggestions.length > 0 && (
              <div className="mt-6 flex flex-wrap gap-3">
                {suggestions.map((g) => (
                  <button key={g.label} type="button" className="btn text-left" onClick={() => patch(g.patch)}>
                    {g.label}
                    <span className="block font-normal">{g.effect}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <div className="on-black relative z-10 self-start p-5 shadow-[0_24px_60px_-12px_rgb(0_0_0/.55)] lg:order-1 lg:-mb-16">
            <Controls scenario={scenario} onChange={patch} />
          </div>
        </div>
        <div className="mt-8 h-[clamp(170px,24vw,300px)] lg:mt-0"><TimeWall result={main} /></div>
        {/* On a phone the controls push the answer off screen, so keep it in view. */}
        <div className="on-black sticky bottom-0 z-20 lg:hidden" aria-hidden="true">
          <div className="wrap flex items-baseline justify-between gap-3 py-2.5">
            {e.fits ? (
              <>
                <span><span className="big text-2xl">{num(e.tokensPerSecondPerUser)}</span> tok/s each</span>
                <span>{percent(1 - e.computeUtilization)} waiting</span>
              </>
            ) : <span className="font-semibold">Doesn’t fit in memory</span>}
          </div>
        </div>
      </header>

      <main>
        {e.fits && (
          <section className="on-black">
            <div className="wrap grid items-center gap-x-14 gap-y-8 py-14 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
              <div>
                <h2 className="text-[clamp(40px,5vw,72px)]">{e.bound === 'memory' ? 'A fast chef with a slow van' : 'Now the chef is the slow one'}</h2>
                <p className="mt-5 max-w-[52ch]">
                  The wall above is the chip’s time for one token.{' '}
                  {e.bound === 'memory'
                    ? <>White is computing, {percent(e.computeUtilization)} of it. Black is waiting.</>
                    : <>It is all white, because the chip never stops computing.</>}{' '}
                  Think of the chip as a chef, and memory as the van that brings every weight from the store, again, for every token.
                </p>
              </div>
              <Kitchen result={main} />
            </div>
          </section>
        )}

        <section className="wrap py-14">
          <h2 className="mb-4 text-[clamp(40px,5vw,72px)]">Where the ceiling is</h2>
          <p className="mb-8 max-w-[70ch]">
            {main.hardware.shortName} can do about {num(calculationsPerWeight(main.hardware, scenario.quant))} calculations in the time one weight
            takes to arrive. Writing a token for one user needs 2. {crossover(main, scenario)}
          </p>
          <Roofline results={results} />
        </section>

        <section className="wrap pb-14">
          <h2 className="mb-8 text-[clamp(40px,5vw,72px)]">
            {results.length > 1 ? 'Speed for each user, side by side' : 'The numbers behind it'}
          </h2>
          <Comparison results={results} />
        </section>
      </main>

      <Method results={results} />
    </>
  )
}
