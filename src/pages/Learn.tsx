import { useMemo, useState, type ReactNode } from 'react'
import { ScenarioLink, Tween } from '../components/bits'
import { Kitchen } from '../components/Kitchen'
import { calculationsPerWeight } from '../engine/decode'
import { findHardware, type Precision } from '../engine/hardware'
import { bytes, num, percent, QUANT_LABEL, tokens } from '../format'
import { prefersStill } from '../motion'
import { CONTEXT_STEPS, evaluate, parseScenario, type Scenario } from '../state/scenario'
import { stepFromUsers, usersFromStep } from '../state/usersSlider'

function Step({ title, children, figure }: { title: string; children: ReactNode; figure: ReactNode }) {
  return (
    <section className="wrap rise grid items-center gap-x-14 gap-y-7 py-[clamp(36px,5vw,72px)] lg:grid-cols-[minmax(0,1fr)_minmax(0,1.45fr)]">
      <div>
        <h2>{title}</h2>
        <div className="mt-4 grid max-w-[56ch] gap-3 text-soft">{children}</div>
      </div>
      <div className="on-panel rounded-[14px] p-[clamp(18px,2.6vw,32px)]">{figure}</div>
    </section>
  )
}

const WORDS = 'The van is late again so the chef waits by the stove'.split(' ')

/** All the weights go past, and one word comes out. */
function FullRead({ scenario }: { scenario: Scenario }) {
  const [count, setCount] = useState(() => (prefersStill() ? WORDS.length : 1))
  const e = evaluate(scenario)[0]!.estimate
  return (
    <div>
      <div className="relative h-32" role="img" aria-label="A bar of weights fills from left to right, and one word appears each time it is full.">
        <div className="slats absolute inset-0 text-[#3a4785]" />
        <div className="slats read-through absolute inset-0 text-lit" onAnimationIteration={() => setCount((n) => (n % WORDS.length) + 1)} />
      </div>
      <p className="mt-3 text-soft">8 billion weights, {bytes(e.weightBytes)}, read in full each time</p>
      <p className="big mt-6 min-h-[3.4em] text-[clamp(22px,2.6vw,32px)] leading-tight!" aria-hidden="true">{WORDS.slice(0, count).join(' ')}</p>
    </div>
  )
}

function Meter({ label, value, share, lit }: { label: string; value: ReactNode; share: number; lit?: boolean }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-4">
        <span>{label}</span>
        <span className="big text-2xl">{value}</span>
      </div>
      <div className="h-7 bg-raised">
        <div className={`slats h-full ${lit ? 'text-lit' : 'text-[#8ea0ff]'}`} style={{ width: `${Math.max(0.6, Math.min(1, share) * 100)}%` }} />
      </div>
    </div>
  )
}

const SHARED = parseScenario('?model=8b&quant=fp8&gpu=h100&batch=1&ctx=512')
const MOST = 256

function ShareTheVan() {
  const [users, setUsers] = useState(8)
  const at = (n: number) => evaluate({ ...SHARED, users: n })[0]!.estimate
  const e = at(users)
  return (
    <div className="grid gap-5">
      <label className="block">
        <span className="flex justify-between font-semibold"><span>People being answered at once</span><span className="tabular-nums">{users}</span></span>
        <input type="range" min={0} max={stepFromUsers(MOST)} value={stepFromUsers(users)} aria-valuetext={`${users} people`}
          onChange={(ev) => setUsers(usersFromStep(Number(ev.target.value), users))} />
      </label>
      <Meter label="Tokens per second, everyone together" value={<Tween value={e.tokensPerSecondTotal} format={num} />} share={e.tokensPerSecondTotal / at(MOST).tokensPerSecondTotal} lit />
      <Meter label="Tokens per second, each person" value={<Tween value={e.tokensPerSecondPerUser} format={num} />} share={e.tokensPerSecondPerUser / at(1).tokensPerSecondPerUser} />
      <Meter label="Time the chip spends computing" value={<Tween value={e.computeUtilization} format={percent} />} share={e.computeUtilization} lit />
    </div>
  )
}

const CHATS = parseScenario('?model=8b&quant=fp8&gpu=h100&batch=16&ctx=4096')
const LENGTHS = CONTEXT_STEPS.filter((c) => c >= 512 && c <= 16384)

function Histories() {
  const [context, setContext] = useState<number>(4096)
  const e = evaluate({ ...CHATS, context })[0]!.estimate
  const history = e.kvBytesPerUser * CHATS.users
  const all = e.weightBytes + history
  return (
    <div className="grid gap-5">
      <label className="block">
        <span className="flex justify-between font-semibold"><span>Length of each chat</span><span>{tokens(context)} tokens</span></span>
        <input type="range" min={0} max={LENGTHS.length - 1} value={LENGTHS.indexOf(context as (typeof LENGTHS)[number])} aria-valuetext={`${context} tokens`}
          onChange={(ev) => setContext(LENGTHS[Number(ev.target.value)]!)} />
      </label>
      <div>
        <div className="mb-2">Read from memory for one round of tokens: {bytes(all)}</div>
        <div className="flex h-16 gap-1">
          <div className="slats text-[#8ea0ff]" style={{ width: `${(e.weightBytes / all) * 100}%` }} />
          <div className="slats text-waste" style={{ width: `${(history / all) * 100}%` }} />
        </div>
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1">
          <span className="inline-flex items-center gap-2"><span className="size-3 rounded-[3px] bg-[#8ea0ff]" />The model, {bytes(e.weightBytes)}</span>
          <span className="inline-flex items-center gap-2"><span className="size-3 rounded-[3px] bg-waste" />{CHATS.users} chat histories, {bytes(history)}</span>
        </div>
      </div>
      <div><span className="big text-4xl"><Tween value={e.tokensPerSecondPerUser} format={num} /></span> <span className="text-soft">tokens per second for each person</span></div>
    </div>
  )
}

function Quantized() {
  const base = parseScenario('?model=8b&quant=fp16&gpu=h100&batch=1&ctx=1024')
  const rows = (['fp16', 'fp8', 'fp4'] as Precision[]).map((quant) => ({ quant, e: evaluate({ ...base, quant })[0]!.estimate }))
  const best = rows[2]!.e.tokensPerSecondPerUser
  return (
    <div className="grid gap-5">
      {rows.map(({ quant, e }) => (
        <Meter key={quant} label={`${QUANT_LABEL[quant]}, ${bytes(e.weightBytes)} to read`} value={`${num(e.tokensPerSecondPerUser)} tok/s`} share={e.tokensPerSecondPerUser / best} />
      ))}
    </div>
  )
}

export function Learn() {
  const gpu = useMemo(() => evaluate(parseScenario('?model=8b&quant=fp8&gpu=h100&batch=1&ctx=4096'))[0]!, [])
  const groq = useMemo(() => evaluate(parseScenario('?model=70b&quant=fp8&gpu=groq-rack&batch=1&ctx=4096'))[0]!, [])
  return (
    <>
      <section className="on-brand">
        <div className="wrap pt-12 pb-14 sm:pt-16">
          <h1 className="max-w-[17ch]">Why fast chips write slowly</h1>
          <p className="mt-5 max-w-[60ch] text-lg text-soft">
            Six ideas explain almost all of it. Think of the chip as a chef, and its memory as a grocery van.
          </p>
        </div>
      </section>

      <Step title="Every word costs a full read" figure={<FullRead scenario={SHARED} />}>
        <p>A model writes one token at a time. A token is a short piece of a word.</p>
        <p>For each one, the chip has to pull every weight in the model out of memory. None of it is kept for the next token, because the chip has no room to hold it.</p>
      </Step>

      <Step title="The chef is quick, the van is slow" figure={<Kitchen result={gpu} />}>
        <p>
          In the time one weight takes to arrive, an H100 could do about {num(calculationsPerWeight(findHardware('h100')!, 'fp8'))} calculations.
          Writing for one person needs two.
        </p>
        <p>So the chef cooks for a moment and then stands at the door. Buying a faster chef changes nothing.</p>
      </Step>

      <Step title="One delivery can feed many people" figure={<ShareTheVan />}>
        <p>Everyone being answered uses the same weights, so one read can serve all of them. This is called batching.</p>
        <p>Drag the slider. The total climbs steeply while each person barely notices, until the chats themselves start to fill the van.</p>
      </Step>

      <Step title="Every chat brings its own baggage" figure={<Histories />}>
        <p>The chip also re-reads the saved history of each chat for every token. That history is called the KV cache, and nobody can share it.</p>
        <p>Long chats can outweigh the model itself. This is why adding users often never makes the chip busy.</p>
      </Step>

      <Step title="Smaller weights arrive sooner" figure={<Quantized />}>
        <p>Quantization stores each weight in fewer bits. Half the bytes is half the wait, so speed nearly doubles.</p>
        <p>The cost is precision. FP8 is usually hard to tell apart from the original, while INT4 can lose some quality.</p>
      </Step>

      <Step title="Or build the pantry into the kitchen" figure={<Kitchen result={groq} />}>
        <p>Groq’s chips keep the weights in memory on the chip itself. It is about 45 times faster than an H100’s, so the wait nearly disappears.</p>
        <p>The catch is size. Each chip holds 500 MB, so a 70B model is spread over a rack of 256 of them.</p>
      </Step>

      <section className="wrap section flex flex-wrap items-center justify-between gap-6">
        <h2 className="max-w-[20ch]">Now try it with your own numbers</h2>
        <div className="flex flex-wrap gap-3">
          <a href="#simulator" className="btn btn-solid">Open the simulator</a>
          <ScenarioLink className="btn" scenario={parseScenario('?model=70b&quant=fp8&gpu=2x-h100&vs=rubin,groq-rack&batch=16&ctx=4096')}>Compare three machines</ScenarioLink>
        </div>
      </section>
    </>
  )
}
