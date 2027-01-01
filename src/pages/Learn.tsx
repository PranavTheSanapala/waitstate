import { useState, type ReactNode } from 'react'
import { Article, type Chapter } from '../components/Article'
import { ScenarioLink, Tween } from '../components/bits'
import { Kitchen } from '../components/Kitchen'
import { calculationsPerWeight } from '../engine/decode'
import { findHardware, type Precision } from '../engine/hardware'
import { findModel } from '../engine/models'
import { bytes, num, percent, QUANT_LABEL, tokens } from '../format'
import { prefersStill } from '../motion'
import { CONTEXT_STEPS, evaluate, parseScenario, type Scenario } from '../state/scenario'
import { stepFromUsers, usersFromStep } from '../state/usersSlider'

const WORDS = 'The van is late again so the chef waits by the stove'.split(' ')

/** All the weights go past, and one word comes out. */
function FullRead({ scenario }: { scenario: Scenario }) {
  const [count, setCount] = useState(() => (prefersStill() ? WORDS.length : 1))
  const e = evaluate(scenario)[0]!.estimate
  return (
    <div>
      <div className="relative h-24" role="img" aria-label="A bar of weights fills from left to right, and one word appears each time it is full.">
        <div className="slats absolute inset-0 text-wait" />
        <div className="slats read absolute inset-0 text-ink" onAnimationIteration={() => setCount((n) => (n % WORDS.length) + 1)} />
      </div>
      <p className="mt-3 text-soft">{num(findModel('8b')!.totalParams / 1e9)} billion weights, {bytes(e.weightReadBytes)} to read each time</p>
      <p className="mt-5 min-h-[2.6em] text-[clamp(21px,2.4vw,28px)] leading-tight tracking-[-.02em]" aria-hidden="true">{WORDS.slice(0, count).join(' ')}</p>
    </div>
  )
}

function Meter({ label, value, share, lit }: { label: string; value: ReactNode; share: number; lit?: boolean }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-4">
        <span>{label}</span>
        <span className="num text-2xl">{value}</span>
      </div>
      <div className="h-6 bg-[#eceae5]">
        <div className={`slats bar h-full ${lit ? 'text-work' : 'text-ink'}`} style={{ width: `${Math.max(0.6, Math.min(1, share) * 100)}%` }} />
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
        <span className="flex justify-between font-medium"><span>People being answered at once</span><span className="tabular-nums">{users}</span></span>
        <input type="range" min={0} max={stepFromUsers(MOST)} value={stepFromUsers(users)} aria-valuetext={`${users} people`}
          onChange={(ev) => setUsers(usersFromStep(Number(ev.target.value), users))} />
      </label>
      <Meter label="Tokens per second, everyone together" value={<Tween value={e.tokensPerSecondTotal} format={num} />} share={e.tokensPerSecondTotal / at(MOST).tokensPerSecondTotal} lit />
      <Meter label="Tokens per second, each person" value={<Tween value={e.tokensPerSecondPerUser} format={num} />} share={e.tokensPerSecondPerUser / at(1).tokensPerSecondPerUser} />
      <Meter label="Time the chip spends computing" value={<Tween value={e.computingShare} format={percent} />} share={e.computingShare} lit />
    </div>
  )
}

const CHATS = parseScenario('?model=8b&quant=fp8&gpu=h100&batch=16&ctx=4096')
const LENGTHS = CONTEXT_STEPS.filter((c) => c >= 512 && c <= 16384)

function Histories() {
  const [context, setContext] = useState<number>(4096)
  const e = evaluate({ ...CHATS, context })[0]!.estimate
  const history = e.kvBytesPerUser * CHATS.users
  const all = e.weightReadBytes + history
  return (
    <div className="grid gap-5">
      <label className="block">
        <span className="flex justify-between font-medium"><span>Length of each chat</span><span>{tokens(context)} tokens</span></span>
        <input type="range" min={0} max={LENGTHS.length - 1} value={LENGTHS.indexOf(context as (typeof LENGTHS)[number])} aria-valuetext={`${context} tokens`}
          onChange={(ev) => setContext(LENGTHS[Number(ev.target.value)]!)} />
      </label>
      <div>
        <div className="mb-2">Read from memory for one round of tokens: {bytes(all)}</div>
        <div className="flex h-12 gap-1">
          <div className="slats bar text-ink" style={{ width: `${(e.weightReadBytes / all) * 100}%` }} />
          <div className="slats bar text-wait" style={{ width: `${(history / all) * 100}%` }} />
        </div>
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1">
          <span className="inline-flex items-center gap-2"><span className="size-3 bg-ink" />The model, {bytes(e.weightReadBytes)}</span>
          <span className="inline-flex items-center gap-2"><span className="size-3 bg-wait" />{CHATS.users} chat histories, {bytes(history)}</span>
        </div>
      </div>
      <div><span className="num text-4xl"><Tween value={e.tokensPerSecondPerUser} format={num} /></span> <span className="text-soft">tokens per second for each person</span></div>
    </div>
  )
}

function Quantized() {
  const base = parseScenario('?model=8b&quant=fp16&gpu=h100&batch=1&ctx=4096')
  const rows = (['fp16', 'fp8', 'fp4'] as Precision[]).map((quant) => ({ quant, e: evaluate({ ...base, quant })[0]!.estimate }))
  const best = rows[2]!.e.tokensPerSecondPerUser
  return (
    <div className="grid gap-5">
      {rows.map(({ quant, e }) => (
        <Meter key={quant} label={`${QUANT_LABEL[quant]}, ${bytes(e.weightReadBytes)} to read`} value={`${num(e.tokensPerSecondPerUser)} tok/s`} share={e.tokensPerSecondPerUser / best} />
      ))}
    </div>
  )
}

const gpu = evaluate(parseScenario('?model=8b&quant=fp8&gpu=h100&batch=1&ctx=4096'))[0]!
const groq = evaluate(parseScenario('?model=70b&quant=fp8&gpu=groq-rack&batch=1&ctx=4096'))[0]!

const inFormat = (quant: Precision) => evaluate({ ...parseScenario('?model=8b&quant=fp16&gpu=h100&batch=1&ctx=4096'), quant })[0]!.estimate.tokensPerSecondPerUser
const fp8Gain = inFormat('fp8') / inFormat('fp16') - 1
const { stepSeconds, widenSeconds } = evaluate(parseScenario('?model=8b&quant=int4&gpu=h100&batch=1&ctx=4096'))[0]!.estimate
const int4Lost = percent(widenSeconds / (1 / inFormat('fp8') - stepSeconds + widenSeconds))

const CHAPTERS: Chapter[] = [
  {
    id: 'full-read', title: 'Every word costs a full read', figure: <FullRead scenario={SHARED} />,
    body: <>
      <p>A model writes one token at a time. A token is a short piece of a word.</p>
      <p>For each one, the chip has to pull every weight in the model out of memory. None of it is kept for the next token, because the chip has no room to hold it.</p>
    </>,
  },
  {
    id: 'chef', title: 'The chef is quick, the van is slow', figure: <Kitchen result={gpu} />, note: 'Llama 3.1 8B in FP8 on one H100, one user.',
    body: <>
      <p>Picture the chip as a chef and its memory as a grocery van. In the time one weight takes to arrive, an H100 could do about {num(calculationsPerWeight(findHardware('h100')!, 'fp8'))} calculations. Writing for one person needs two.</p>
      <p>So the chef cooks for a moment and then stands at the door. A faster chef would barely change the wait.</p>
    </>,
  },
  {
    id: 'batching', title: 'One delivery can feed many people', figure: <ShareTheVan />, note: `Estimated for Llama 3.1 8B in FP8 on one H100, with short ${SHARED.context}-token chats.`,
    body: <>
      <p>Everyone being answered uses the same weights, so one read can serve all of them. This is called batching.</p>
      <p>Drag the slider. The total climbs steeply while each person barely notices, until the chats themselves start to fill the van.</p>
    </>,
  },
  {
    id: 'histories', title: 'Every chat adds to the load', figure: <Histories />, note: `Estimated for Llama 3.1 8B in FP8 on one H100, with ${CHATS.users} users.`,
    body: <>
      <p>The chip also re-reads the saved history of each chat for every token. That history is called the KV cache, and chats can’t share it.</p>
      <p>Long chats can outweigh the model itself. This is why adding users often never makes the chip busy.</p>
    </>,
  },
  {
    id: 'quantization', title: 'Smaller weights arrive sooner', figure: <Quantized />, note: 'Estimated for Llama 3.1 8B on one H100, one user with a 4K-token chat.',
    body: <>
      <p>Quantization stores each weight in fewer bits. Half the bytes is half the reading. Unpacking them takes some of that back, so FP8 makes this model about {percent(fp8Gain)} faster and not twice as fast.</p>
      <p>An H100 can’t calculate in 4 bits, so it has to widen every INT4 weight first. That eats {int4Lost} of what INT4 saves over FP8 here. Newer chips such as the B200 skip that step.</p>
      <p>The cost is precision. FP8 is usually hard to tell apart from the original, while INT4 can lose some quality.</p>
    </>,
  },
  {
    id: 'on-chip', title: 'Move the pantry into the kitchen', figure: <Kitchen result={groq} />, note: 'Llama 3.1 70B in FP8 on a Groq rack, one user.',
    body: <>
      <p>Groq’s chips keep the weights in memory on the chip itself. It is about {num(groq.hardware.bandwidth / gpu.hardware.bandwidth)} times faster than an H100’s, so the wait nearly disappears.</p>
      <p>The catch is size. Each chip holds {bytes(groq.hardware.memoryBytes)}, so a 70B model is spread over a rack of {groq.hardware.chipsPerUnit} of them.</p>
    </>,
  },
]

export function Learn() {
  return (
    <Article
      title="Why fast chips write slowly" chapters={CHAPTERS}
      intro="Six ideas explain almost all of it. Most of the figures below are live, so drag the sliders."
      end={
        <div className="mt-16 flex flex-wrap gap-3 border-t border-line pt-10">
          <a href="#simulator" className="btn btn-ink">Try your own numbers</a>
          <ScenarioLink className="btn" scenario={parseScenario('?model=70b&quant=fp8&gpu=2x-h100&vs=rubin,groq-rack&batch=16&ctx=4096')}>Compare three machines</ScenarioLink>
        </div>
      }
    />
  )
}
