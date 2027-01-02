import { useMemo, useRef, useState, type ReactNode } from 'react'
import { Mark } from '../brand/Mark'
import { calculationsPerWeight, computeBoundAt, takesTurns, type DecodeEstimate } from '../engine/decode'
import { bytes, num, percent, QUANT_LABEL, seconds, tokens } from '../format'
import { evaluate, formatScenario, type RigResult, type Scenario } from '../state/scenario'
import { suggest } from '../suggestions'
import { Tween } from './bits'
import { Comparison } from './Comparison'
import { Controls } from './Controls'
import { Kitchen } from './Kitchen'
import { Roofline } from './Roofline'

const TABS = [['kitchen', 'Kitchen'], ['chart', 'Roofline'], ['compare', 'Compare']] as const
type Tab = (typeof TABS)[number][0]

/** What the chart shows, in words: does adding users ever make compute the limit? */
function crossover(r: RigResult, s: Scenario): string {
  const { estimate: e, label } = r
  const at = computeBoundAt(r.workload)
  if (at === null) {
    return s.context === 0
      ? `However many users you add, ${label} stays limited by memory.`
      : `However many users you add, ${label} stays limited by memory, because each one brings a ${tokens(s.context)}-token history that has to be read again for every token.`
  }
  if (at > e.maxUsers) return `Compute would become the limit at ${num(at)} users, but memory runs out at ${num(e.maxUsers)}.`
  return at <= 1 ? `Compute is the limit on ${label} from the first user.` : `From ${num(at)} users on, ${label} is limited by compute instead of memory.`
}

/** About three words for every four tokens. */
const words = (rate: number) => `tokens per second, or about ${num(rate * 0.75)} words`

/** Speed gained by halving one part of the step. */
const gain = (e: DecodeEstimate, part: number) => percent(e.stepSeconds / (e.stepSeconds - part / 2) - 1)

function Stat({ label, children, note, wide }: { label: string; children: ReactNode; note: string; wide?: boolean }) {
  return (
    <div className={`bg-white p-4 sm:p-5 ${wide ? 'col-span-2' : ''}`}>
      <dt className="mono text-soft">{label}</dt>
      <dd>
        <span className={`num mt-2 block ${wide ? 'text-[clamp(44px,4.6vw,60px)]' : 'text-[clamp(28px,3vw,40px)]'}`}>{children}</span>
        <span className="mt-1.5 block text-sm text-soft">{note}</span>
      </dd>
    </div>
  )
}

/** One token's time, drawn in slats. The blue ones are the chip computing. */
function TimeStrip({ result: { estimate: e } }: { result: RigResult }) {
  const busy = e.computingShare
  const sweep = Math.min(6000, Math.max(900, 3000 + 1000 * Math.log10(e.stepSeconds / 0.003)))
  return (
    <div className="border-t border-line p-4 sm:p-5">
      <div className="relative h-9 overflow-hidden" role="img" aria-label={`One token takes ${seconds(e.stepSeconds)}: ${percent(busy)} of it computing, ${percent(1 - busy)} waiting.`}>
        <div className="slats absolute inset-0 text-wait" />
        <div className="bar absolute inset-y-0 left-0 overflow-hidden" style={{ width: `max(4px, ${busy * 100}%)` }}><div className="slats h-full w-[2000px] text-work" /></div>
        <div className="playhead absolute inset-0 border-l border-ink" style={{ animationDuration: `${sweep}ms` }} />
      </div>
      <div className="mt-2.5 flex flex-wrap justify-between gap-x-6 gap-y-1 text-sm">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-work" />Computing, {percent(busy)}</span>
        <span className="text-soft">One token takes {seconds(e.stepSeconds)}</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-wait" />Waiting, {percent(1 - busy)}</span>
      </div>
    </div>
  )
}

/** Where the real speed probably lies, and what that rests on. */
function LikelyRange({ result: { estimate: e, range, hardware } }: { result: RigResult }) {
  if (!range) return <p className="border-t border-line px-4 py-3 text-sm text-soft sm:px-5">No range here, because you set the share of bandwidth yourself.</p>
  // The bar runs from zero, so a wide range looks as wide as it is.
  const at = (speed: number) => `${(speed / range.high) * 100}%`
  return (
    <div className="grid items-center gap-x-6 gap-y-2.5 border-t border-line p-4 sm:grid-cols-2 sm:px-5">
      <p className="text-sm">
        Likely <span className="font-medium">{num(range.low)} to {num(range.high)}</span> tokens per second for each user.{' '}
        <span className="text-soft">
          {range.basis === 'checked'
            ? `From how far off we were on ${range.results} published results for similar setups.`
            : 'There are too few published results for this chip, so this covers our worst misses on others.'}
        </span>{' '}
        <a href="#method" className="underline underline-offset-4">How we check</a>
        {hardware.memoryKind === 'gddr' && !hardware.inServers && <>{' · '}<a href="#method/same-card" className="underline underline-offset-4">Why PCs differ</a></>}
      </p>
      <div className="relative h-4 bg-[#eceae6]" aria-hidden="true">
        <div className="slats bar absolute inset-y-0 text-wait" style={{ left: at(range.low), right: 0 }} />
        <div className="absolute -inset-y-1 w-0.5 bg-ink" style={{ left: at(e.tokensPerSecondPerUser) }} />
      </div>
    </div>
  )
}

/** The other half of what people feel: how long nothing happens after they press Enter. */
function FirstWord({ result: { firstToken, estimate: e }, users, context }: { result: RigResult; users: number; context: number }) {
  if (!firstToken) return null
  const { seconds: wait, range } = firstToken
  return (
    <div className="grid items-baseline gap-x-6 gap-y-1.5 border-t border-line p-4 sm:grid-cols-2 sm:px-5">
      <p>
        First word after <span className="font-medium"><Tween value={wait} format={seconds} /></span>
        {range && <span className="text-sm text-soft">, likely {seconds(range.low)} to {seconds(range.high)}</span>}
      </p>
      <p className="text-sm text-soft">
        The chip reads the whole {tokens(context)}-token chat first{users > 1 ? ', while the others go on writing' : ''}. That takes as long as writing {num(wait / e.stepSeconds)} tokens. If it still remembers the chat, only your new message counts.{' '}
        <a href="#method/first-word" className="text-ink underline underline-offset-4">How we know</a>
      </p>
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
  if (state?.ok === false) {
    return <input className="control max-w-72" readOnly autoFocus aria-label="Link to this setup" value={link} onFocus={(e) => e.target.select()} />
  }
  return (
    <button type="button" className="btn !min-h-9 !px-3 text-sm" onClick={copy}>
      <span aria-live="polite">{state?.ok ? 'Link copied' : 'Copy link'}</span>
    </button>
  )
}

/** The product itself: the home page and the simulator page both show this window. */
export function Workbench({ scenario, onChange }: { scenario: Scenario; onChange: (patch: Partial<Scenario>) => void }) {
  const [tab, setTab] = useState<Tab>('kitchen')
  const results = useMemo(() => evaluate(scenario), [scenario])
  const suggestions = useMemo(() => suggest(scenario), [scenario])
  const main = results[0]!
  const e = main.estimate
  const title = useRef<HTMLHeadingElement>(null)
  const name = `${main.workload.model.name} on ${main.label}`

  return (
    <div className="window text-ink">
      <div className="flex min-h-14 items-center gap-3 border-b border-line bg-white px-4 max-lg:sticky max-lg:top-16 max-lg:z-10 sm:px-5">
        <Mark className="size-4 flex-none" />
        <div className="mr-auto min-w-0 py-1.5">
          <h2 ref={title} tabIndex={-1} className="truncate text-base! leading-normal! font-medium! tracking-normal! outline-none">{name}</h2>
          {/* On phones the controls are far from the figures, so the answer travels with the title. */}
          <p className="truncate text-sm text-soft lg:hidden" aria-hidden="true">{e.fits ? `${num(e.tokensPerSecondPerUser)} tok/s, waiting ${percent(1 - e.computingShare)}` : 'Doesn’t fit'}</p>
        </div>
        <CopyLink query={formatScenario(scenario)} />
      </div>
      <div className="grid lg:grid-cols-[304px_minmax(0,1fr)] lg:grid-rows-[auto_1fr]">
        <div className="min-w-0 lg:col-start-2">
          {e.fits ? (
            <>
              <dl className="grid grid-cols-2 gap-px bg-[#dedcd8] sm:grid-cols-4">
                {scenario.users === 1 ? (
                  <Stat wide label="Writing speed" note={words(e.tokensPerSecondPerUser)}><Tween value={e.tokensPerSecondPerUser} format={num} /></Stat>
                ) : (
                  <>
                    <Stat label="Each user" note={words(e.tokensPerSecondPerUser)}><Tween value={e.tokensPerSecondPerUser} format={num} /></Stat>
                    <Stat label={`All ${scenario.users} users`} note="tokens per second"><Tween value={e.tokensPerSecondTotal} format={num} /></Stat>
                  </>
                )}
                <Stat label="Waiting" note={takesTurns(main.workload) ? 'of the time, each card sits idle' : 'of the time, the chip sits idle'}><Tween value={1 - e.computingShare} format={percent} /></Stat>
                <Stat label="Limited by" note={e.bound === 'memory' ? `Twice the compute adds ${gain(e, e.computeSeconds)}` : `Twice the memory speed adds ${gain(e, e.memorySeconds)}`}>{e.bound === 'memory' ? 'Memory' : 'Compute'}</Stat>
              </dl>
              <LikelyRange result={main} />
              <FirstWord result={main} users={scenario.users} context={scenario.context} />
              <TimeStrip result={main} />
            </>
          ) : (
            <div className="p-5 sm:p-7" role="status">
              <h3 className="text-[26px]!">{e.maxUsers < 1 ? 'It doesn’t fit' : `Room for ${num(e.maxUsers)} users, not ${scenario.users}`}</h3>
              <p className="mt-2 max-w-[62ch] text-soft">
                The weights take {bytes(e.weightBytes)} in {QUANT_LABEL[scenario.quant]}
                {scenario.context > 0 && <>, and each user’s {tokens(scenario.context)}-token history adds {bytes(e.kvBytesPerUser)}</>}.
                {' '}{main.label} {main.rig.units > 1 ? 'have' : 'has'} {bytes(e.usableBytes)} to give, so there is no speed to show.
              </p>
            </div>
          )}
        </div>
        <div className="border-line bg-[#faf9f7] p-4 max-lg:border-t sm:p-5 lg:col-start-1 lg:row-span-2 lg:row-start-1 lg:border-r">
          <Controls scenario={scenario} onChange={onChange} />
        </div>
        <div className="flex min-w-0 flex-col border-t border-line lg:col-start-2">
          {suggestions.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 border-b border-line px-4 py-2 sm:px-5">
              <span className="mr-2 text-sm text-soft">{e.fits ? 'Try next' : 'What would work'}</span>
              {suggestions.map((g) => (
                <button key={g.label} type="button" className="btn !min-h-10 !justify-start !px-3 text-left text-sm" onClick={() => { onChange(g.patch); title.current?.focus({ preventScroll: true }) }}>
                  <span>{g.label} <span className="font-normal text-soft">{g.effect}</span></span>
                </button>
              ))}
            </div>
          )}
          <div role="tablist" aria-label="Views" className="flex gap-5 border-b border-line px-4 sm:px-5"
            onKeyDown={(ev) => {
              const at = TABS.findIndex(([id]) => id === tab)
              const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: TABS.length - 1 }[ev.key]
              if (to === undefined) return
              ev.preventDefault()
              const next = TABS[(to + TABS.length) % TABS.length]![0]
              setTab(next)
              document.getElementById(`tab-${next}`)?.focus()
            }}>
            {TABS.map(([id, label]) => (
              <button key={id} id={`tab-${id}`} type="button" role="tab" aria-selected={tab === id} aria-controls="view" tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)}
                className={`relative min-h-11 transition-colors ${tab === id ? 'font-medium after:absolute after:inset-x-0 after:-bottom-px after:h-0.5 after:bg-ink' : 'text-soft hover:text-ink'}`}>
                {label}
              </button>
            ))}
          </div>
          <div id="view" role="tabpanel" tabIndex={0} aria-labelledby={`tab-${tab}`} key={tab} className="enter flex-1 p-4 sm:p-5">
            {tab === 'chart' && (
              <>
                <p className="mb-4 max-w-[78ch] text-sm text-soft">
                  {main.hardware.shortName} could do {num(calculationsPerWeight(main.hardware, scenario.quant))} calculations while one weight arrives. One user needs 2.{e.fits && ` ${crossover(main, scenario)}`}
                </p>
                <Roofline results={results} />
              </>
            )}
            {tab === 'kitchen' && (e.fits ? <Kitchen result={main} /> : <p className="text-soft">Nothing is cooking. The ingredients don’t fit in the store, so pick one of the changes above.</p>)}
            {tab === 'compare' && (
              <>
                {results.length === 1 && (
                  <p className="mb-5 flex flex-wrap items-center gap-3 text-soft">
                    One machine so far.
                    <button type="button" className="btn !min-h-9 text-sm" onClick={() => { onChange({ rigs: [...scenario.rigs, ...['rubin', 'groq-rack', 'h100'].filter((id) => id !== scenario.rigs[0]!.hardwareId).slice(0, 2).map((hardwareId) => ({ hardwareId, units: 1 }))] }); title.current?.focus({ preventScroll: true }) }}>Add two more to compare</button>
                  </p>
                )}
                <Comparison results={results} />
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
