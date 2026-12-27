import { useMemo, useState, type ReactNode } from 'react'
import { Tween } from '../components/bits'
import { Comparison } from '../components/Comparison'
import { Controls } from '../components/Controls'
import { Kitchen } from '../components/Kitchen'
import { Roofline } from '../components/Roofline'
import { TimeWall } from '../components/TimeWall'
import { calculationsPerWeight, computeBoundAt } from '../engine/decode'
import { bytes, num, percent, QUANT_LABEL, tokens } from '../format'
import { evaluate, formatScenario, type RigResult, type Scenario } from '../state/scenario'
import { suggest } from '../suggestions'

/** The verdict, in one line. */
function headline({ estimate: e, label, workload, rig }: RigResult): ReactNode {
  const many = rig.units > 1
  if (!e.fits) {
    return e.maxUsers < 1
      ? <>{workload.model.name} doesn’t fit on {label}</>
      : <>{label} {many ? 'have' : 'has'} room for {num(e.maxUsers)} users, not {workload.users}</>
  }
  if (e.bound === 'compute') return <>{label} {many ? 'are' : 'is'} flat out</>
  return <>{label} {many ? 'spend' : 'spends'} <Tween value={1 - e.computeUtilization} format={percent} /> of {many ? 'their' : 'its'} time waiting</>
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

function Stat({ value, label }: { value: ReactNode; label: string }) {
  return (
    <div className="flex flex-col-reverse justify-end">
      <dt className="mt-2 max-w-[20ch] leading-snug text-soft">{label}</dt>
      <dd className="big text-[clamp(34px,4.2vw,58px)]">{value}</dd>
    </div>
  )
}

function CopyLink({ query }: { query: string }) {
  // Remember which link was copied, so any change to the setup resets the button.
  const [copied, setCopied] = useState<{ link: string; ok: boolean } | null>(null)
  const link = `${location.origin}${location.pathname}${query}#simulator`
  const state = copied?.link === link ? copied : null
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link)
      setCopied({ link, ok: true })
    } catch {
      setCopied({ link, ok: false })
    }
  }
  return (
    <>
      <button type="button" className="btn btn-solid" onClick={copy}>
        <span aria-live="polite">{state?.ok ? 'Link copied' : 'Copy link to this setup'}</span>
      </button>
      {state?.ok === false && (
        <input className="control basis-full" readOnly aria-label="Link to this setup" value={link} onFocus={(ev) => ev.target.select()} />
      )}
    </>
  )
}

export function Simulator({ scenario, onChange }: { scenario: Scenario; onChange: (patch: Partial<Scenario>) => void }) {
  const results = useMemo(() => evaluate(scenario), [scenario])
  const suggestions = useMemo(() => suggest(scenario), [scenario])
  const main = results[0]!
  const e = main.estimate

  return (
    <>
      <section className="on-brand">
        <div className="wrap relative grid gap-x-12 gap-y-8 pt-8 lg:pt-12 lg:grid-cols-[340px_minmax(0,1fr)]">
          <div className="lg:order-2">
            <h1 className="max-w-[17ch]" aria-live="polite">{headline(main)}</h1>
            {e.fits ? (
              <dl className="mt-8 grid grid-cols-2 gap-x-8 gap-y-5 sm:grid-cols-3">
                <Stat value={<Tween value={e.tokensPerSecondPerUser} format={num} />} label="tokens per second, each user" />
                <Stat value={<Tween value={e.tokensPerSecondTotal} format={num} />} label="tokens per second, all users" />
                <Stat value={e.bound === 'memory' ? 'Memory' : 'Compute'} label={`is the limit (${e.bound}-bound)`} />
              </dl>
            ) : (
              <p className="mt-6 max-w-[60ch] text-lg">
                The weights take {bytes(e.weightBytes)} in {QUANT_LABEL[scenario.quant]}
                {scenario.context > 0 && <>, and each user’s {tokens(scenario.context)}-token history adds {bytes(e.kvBytesPerUser)}</>}.
                {' '}{main.label} {main.rig.units > 1 ? 'have' : 'has'} {bytes(e.usableBytes)} to give them, so there is no speed to show.
              </p>
            )}
            <div className="mt-7 flex flex-wrap items-start gap-3">
                {suggestions.map((g) => (
                  <button key={g.label} type="button" className="btn text-left" onClick={() => onChange(g.patch)}>
                    {g.label}
                    <span className="block font-normal text-soft">{g.effect}</span>
                  </button>
                ))}
              <CopyLink query={formatScenario(scenario)} />
            </div>
          </div>
          <div className="on-panel relative z-10 lift self-start rounded-[14px] p-5 lg:order-1 lg:-mb-16">
            <Controls scenario={scenario} onChange={onChange} />
          </div>
        </div>
        <div className="mt-8 h-[clamp(170px,24vw,300px)] lg:mt-0"><TimeWall result={main} /></div>
        {/* On a phone the controls push the answer off screen, so keep it in view. */}
        <div className="on-panel sticky bottom-0 z-20 lg:hidden" aria-hidden="true">
          <div className="wrap flex items-baseline justify-between gap-3 py-2.5">
            {e.fits ? (
              <>
                <span><span className="big text-2xl">{num(e.tokensPerSecondPerUser)}</span> tok/s each</span>
                <span>{percent(1 - e.computeUtilization)} waiting</span>
              </>
            ) : <span className="font-semibold">Doesn’t fit in memory</span>}
          </div>
        </div>
      </section>

        {e.fits && (
          <section className="on-panel">
            <div className="wrap grid items-center gap-x-14 gap-y-8 section lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
              <div>
                <h2>{e.bound === 'memory' ? 'A fast chef with a slow van' : 'Now the chef is the slow one'}</h2>
                <p className="mt-5 max-w-[52ch]">
                  The wall above is the chip’s time for one token.{' '}
                  {e.bound === 'memory'
                    ? <>Lit is computing, {percent(e.computeUtilization)} of it. Dark is waiting.</>
                    : <>It is all lit, because the chip never stops computing.</>}{' '}
                  Think of the chip as a chef, and memory as the van that brings every weight from the store, again, for every token.
                </p>
              </div>
              <Kitchen result={main} />
            </div>
          </section>
        )}

        <section className="wrap section">
          <h2 className="mb-4">Where the ceiling is</h2>
          <p className="mb-8 max-w-[70ch]">
            {main.hardware.shortName} can do about {num(calculationsPerWeight(main.hardware, scenario.quant))} calculations in the time one weight
            takes to arrive. Writing a token for one user needs 2. {crossover(main, scenario)}
          </p>
          <Roofline results={results} />
        </section>

        <section className="wrap pb-[clamp(48px,7vw,96px)]">
          <h2 className="mb-8">
            {results.length > 1 ? 'Speed for each user, side by side' : 'The numbers behind it'}
          </h2>
          <Comparison results={results} />
        </section>
    </>
  )
}
