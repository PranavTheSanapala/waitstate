import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Bottleneck, DOTS, SLOTS } from '../components/Bottleneck'
import { ScenarioLink } from '../components/bits'
import { Exploded } from '../components/Exploded'
import { BitsIcon, CardIcon, PeopleIcon, StackIcon } from '../components/iso'
import { Light } from '../components/Light'
import { FITTED, HELD_OUT, Measured, missOf } from '../components/Measured'
import { Reveal } from '../components/Reveal'
import { Ticker } from '../components/Shell'
import { Steps, useSteps } from '../components/Steps'
import { TokenRace } from '../components/TokenRace'
import { Workbench } from '../components/Workbench'
import { findHardware, HARDWARE } from '../engine/hardware'
import { CUSTOM_MAX_B, CUSTOM_MIN_B } from '../engine/models'
import { bytes, num } from '../format'
import { useOnScreen, useStill } from '../motion'
import { DEFAULT_SCENARIO, evaluate, formatScenario, parseScenario, type Scenario } from '../state/scenario'

const speed = (s: Scenario) => evaluate(s)[0]!.estimate
const CHIPS_PER_RACK = findHardware('groq-rack')!.chipsPerUnit
/** The chips the headline walks through, once, ending where it began. */
const TOUR = ['h100', 'rtx4090', 'rubin', 'm4max'].map((hardwareId) => [{ hardwareId, units: 1 }])

function Hero({ scenario, onChange }: { scenario: Scenario; onChange: (patch: Partial<Scenario>) => void }) {
  const still = useStill()
  const [stop, setStop] = useState(0)
  const [touring, setTouring] = useState(() => formatScenario(scenario) === formatScenario(DEFAULT_SCENARIO))
  const moving = touring && !still
  useEffect(() => {
    if (!moving) return
    const timer = setTimeout(() => (stop === TOUR.length ? setTouring(false) : setStop(stop + 1)), 3800)
    return () => clearTimeout(timer)
  }, [moving, stop])

  // The window shows the chip in the headline until the visitor takes over.
  const shown = moving ? { ...scenario, rigs: TOUR[stop % TOUR.length]! } : scenario
  const takeOver = () => {
    if (!moving) return
    setTouring(false)
    onChange({ rigs: shown.rigs })
  }
  const rig = evaluate(shown)[0]!
  return (
    <>
      <div className="wrap relative pt-[clamp(44px,5vw,72px)] pb-[clamp(28px,3vw,44px)] text-center">
        <h1>
          <span className="sr-only">See how long your {rig.label} {rig.rig.units > 1 ? 'wait' : 'waits'}</span>
          <span aria-hidden="true">See how long<br />your <span key={rig.label} className="swap">{rig.label}</span> {rig.rig.units > 1 ? 'wait' : 'waits'}</span>
        </h1>
        <p className="mx-auto mt-6 max-w-[56ch] text-lg text-soft">
          A free simulator for AI speed. Pick a model and a chip to see how fast it writes, and how long the chip stands idle waiting for its memory.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-3">
          <button type="button" className="btn btn-ink" onClick={() => { takeOver(); document.getElementById('gpu')?.focus({ preventScroll: true }); document.getElementById('try')?.scrollIntoView({ behavior: still ? 'auto' : 'smooth' }) }}>Try your chip</button>
          <a href="#learn" className="btn">How it works</a>
        </div>
      </div>
      <div id="try" className="wrap relative pb-[clamp(48px,6vw,88px)]" onPointerDownCapture={takeOver} onKeyDownCapture={takeOver}>
        <div className="settle"><Workbench scenario={shown} onChange={onChange} /></div>
      </div>
    </>
  )
}

const READING = [
  { title: 'Every token reads the whole model', body: `Each dot here is ten million weights, so these ${DOTS} dots are an 8B model. All of them leave memory to write one token, and then again for the next.` },
  { title: 'They arrive through a narrow opening', body: 'The weights sit in memory chips beside the processor. The link between the two is far slower than the processor itself.' },
  { title: 'So the processor stands and waits', body: `While one weight arrives, an H100 could do ${SLOTS} calculations. Writing for one person needs two of them.` },
]

function Reading() {
  const box = useRef<HTMLDivElement>(null)
  const state = useSteps(READING.length, useOnScreen(box), 7000)
  return (
    <section className="wrap section">
      <Reveal text="The math is quick. Fetching the numbers is not." className="max-w-[19ch]" />
      <div ref={box} className="mt-12 grid items-center gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <Bottleneck step={state.step} />
        <Steps items={READING} state={state} />
      </div>
    </section>
  )
}

interface Case { icon: ReactNode; ask: string; scenario: Scenario; answer: (s: Scenario) => string }

/** Real questions, answered by the engine and not by hand. */
const CASES: Case[] = [
  {
    icon: <CardIcon />, ask: 'Will a 70B model run on my RTX 4090?',
    scenario: parseScenario('?model=70b&quant=int4&gpu=rtx4090&batch=1&ctx=4096'),
    answer: (s) => {
      const e = speed(s)
      return e.fits ? `Yes, at ${num(e.tokensPerSecondPerUser)} tokens per second.` : `No. INT4 weights take ${bytes(e.weightBytes)} and the card has ${bytes(e.usableBytes)} to give. You need ${e.unitsNeeded} cards.`
    },
  },
  {
    icon: <BitsIcon />, ask: 'Does INT4 make chat feel faster?',
    scenario: parseScenario('?model=32b&quant=int4&gpu=h100&batch=1&ctx=4096'),
    answer: (s) => {
      const range = evaluate(s)[0]!.range!
      return `A little, for one user. A 32B model on an H100 goes from about ${num(speed({ ...s, quant: 'fp8' }).tokensPerSecondPerUser)} tokens per second in FP8 to somewhere between ${num(range.low)} and ${num(range.high)}.`
    },
  },
  {
    icon: <PeopleIcon />, ask: 'How many people can share one H100?',
    scenario: parseScenario('?model=8b&quant=fp8&gpu=h100&batch=64&ctx=4096'),
    answer: (s) => `An 8B model has room for ${num(speed(s).maxUsers)} chats of 4K tokens. With ${s.users} going, each gets ${num(speed(s).tokensPerSecondPerUser)} tokens per second.`,
  },
  {
    icon: <StackIcon />, ask: 'What does on-chip memory buy you?',
    scenario: parseScenario('?model=70b&quant=fp8&gpu=groq-rack&vs=h200&batch=1&ctx=4096'),
    answer: (s) => {
      const [groq, h200] = evaluate(s)
      return `About ${num(groq!.estimate.tokensPerSecondPerUser / h200!.estimate.tokensPerSecondPerUser)} times the speed of an H200 for one user on a 70B model. It takes a rack of ${CHIPS_PER_RACK} chips.`
    },
  },
]

const FAQ: [string, ReactNode][] = [
  ['How accurate is it?', <>For 1 to 64 users on one H100, estimates land within {missOf([...HELD_OUT, ...FITTED])} of published tests of ordinary models. Several GPUs, 4-bit formats and mixture-of-experts models are rougher, and the simulator shows a range for each. <a className="link" href="#method">The math page</a> shows the comparison.</>],
  ['Why doesn’t adding users always keep the chip busy?', 'Everyone shares one read of the weights, but each chat has a history that must be read separately for every token. With long chats, those histories fill the link before the chip runs out of compute.'],
  ['Can I use a model that isn’t listed?', `Yes. Choose “Custom size” and set any size from ${CUSTOM_MIN_B} to ${CUSTOM_MAX_B} billion parameters. It is treated as a standard dense model, so its chat-history size is an estimate.`],
  ['Why isn’t the Groq rack millions of tokens per second?', `Dividing the rack’s total memory speed by the model size gives that figure, but one user’s token visits the ${CHIPS_PER_RACK} chips one after another. It moves at the speed of a single chip.`],
  ['Does it send my setup anywhere?', 'No. Everything is worked out in your browser. The one thing the site sends is a random number that counts how many people have it open.'],
]

export function Home({ scenario, onChange }: { scenario: Scenario; onChange: (patch: Partial<Scenario>) => void }) {
  return (
    <>
      <Ticker />
      <section data-surface="plaster" className="relative overflow-hidden bg-plaster">
        <Light />
        <Hero scenario={scenario} onChange={onChange} />
      </section>

      <section className="wrap section">
        <Reveal text="The same answer, written by three machines" className="mb-8 max-w-[18ch]" />
        <TokenRace />
      </section>

      <Reading />

      <section data-surface="stone" className="bg-stone">
        <div className="wrap section">
          <Reveal text="Take an H100 apart and you can see why" className="mx-auto mb-6 max-w-[18ch] text-center" />
          <Exploded />
        </div>
      </section>

      <section data-surface="mist" className="bg-mist">
        <div className="wrap section">
          <Reveal text="Check before you buy" />
          <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {CASES.map((c) => (
              <ScenarioLink key={c.ask} scenario={c.scenario} className="group flex flex-col rounded-[10px] bg-white p-6 transition-shadow duration-300 hover:shadow-[0_18px_44px_-14px_rgb(27_26_23/.3)]">
                <span className="transition-transform duration-500 ease-(--ease) group-hover:-translate-y-1.5">{c.icon}</span>
                <h3 className="mt-6">{c.ask}</h3>
                <span className="mt-3 mb-6 text-soft">{c.answer(c.scenario)}</span>
                <span className="link mt-auto">Open this setup</span>
              </ScenarioLink>
            ))}
          </div>
        </div>
      </section>

      <section className="wrap section grid gap-x-20 gap-y-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
        <div>
          <Reveal text="Checked against real runs" className="max-w-[12ch]" />
          <p className="mt-5 max-w-[46ch] text-soft">
            These tests played no part in tuning the model. One H100 answers 1 to 64 people with Qwen3 8B, and the estimates land within {missOf(HELD_OUT)}. Mixture-of-experts models and several GPUs are rougher.
          </p>
          <p className="mt-4"><a className="link" href="#method">See the math and what it leaves out</a></p>
        </div>
        <Measured rows={HELD_OUT} />
      </section>

      <section className="wrap section grid gap-x-20 gap-y-8 pt-0! lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
        <Reveal text="Questions" />
        <div className="border-t border-line">
          {FAQ.map(([q, a]) => (
            <details key={q} className="faq border-b border-line" name="faq">
              <summary className="flex min-h-16 items-center justify-between gap-6 py-4 text-[19px] tracking-[-.012em]">{q}</summary>
              <p className="enter max-w-[66ch] pb-6 text-soft">{a}</p>
            </details>
          ))}
        </div>
      </section>

      <section data-surface="plaster" className="relative overflow-hidden bg-plaster">
        <Light />
        <div className="wrap section relative text-center">
          <Reveal text="Find out what your chip is waiting for" className="mx-auto max-w-[16ch]" />
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <a href="#simulator" className="btn btn-ink">Open the simulator</a>
            <a href="#hardware" className="btn">Compare {HARDWARE.length} chips</a>
          </div>
        </div>
      </section>
    </>
  )
}
