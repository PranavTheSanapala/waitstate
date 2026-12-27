import { useMemo } from 'react'
import { ScenarioLink, Tween } from '../components/bits'
import { TimeWall } from '../components/TimeWall'
import { TokenRace } from '../components/TokenRace'
import { bytes, num } from '../format'
import { DEFAULT_SCENARIO, evaluate, parseScenario, type Scenario } from '../state/scenario'

interface Question {
  ask: string
  scenario: Scenario
  answer: (s: Scenario) => string
}

/** Keeps its width while the headline counts up, so the line breaks stay put. */
const oneDecimal = (share: number) => `${(share * 100).toFixed(1)}%`

const speed = (s: Scenario) => evaluate(s)[0]!.estimate

/** Real questions, answered by the engine and not by hand. */
const QUESTIONS: Question[] = [
  {
    ask: 'Will a 70B model run on my RTX 4090?',
    scenario: parseScenario('?model=70b&quant=int4&gpu=rtx4090&batch=1&ctx=4096'),
    answer: (s) => {
      const e = speed(s)
      return e.fits
        ? `Yes, at ${num(e.tokensPerSecondPerUser)} tokens per second.`
        : `No. Even in INT4 the weights take ${bytes(e.weightBytes)}, and the card has ${bytes(e.usableBytes)} to give. You would need ${e.unitsNeeded} cards.`
    },
  },
  {
    ask: 'Does INT4 make chat feel faster?',
    scenario: parseScenario('?model=32b&quant=int4&gpu=h100&batch=1&ctx=4096'),
    answer: (s) =>
      `Yes, while memory is the limit. A 32B model on an H100 goes from ${num(speed({ ...s, quant: 'fp8' }).tokensPerSecondPerUser)} to ${num(speed(s).tokensPerSecondPerUser)} tokens per second.`,
  },
  {
    ask: 'How many people can share one H100?',
    scenario: parseScenario('?model=8b&quant=fp8&gpu=h100&batch=64&ctx=4096'),
    answer: (s) => {
      const e = speed(s)
      return `An 8B model has room for ${num(e.maxUsers)} chats of 4K tokens. With ${s.users} people on it, each still gets ${num(e.tokensPerSecondPerUser)} tokens per second.`
    },
  },
]

export function Home() {
  const main = useMemo(() => evaluate(DEFAULT_SCENARIO)[0]!, [])
  return (
    <>
      <section className="on-brand overflow-hidden">
        <div className="wrap pt-12 pb-10 sm:pt-20">
          <h1 className="max-w-[16ch] text-[clamp(42px,7.4vw,104px)]">
            Your GPU spends <Tween value={1 - main.estimate.computeUtilization} from={0.1} ms={1400} format={oneDecimal} /> of its time waiting
          </h1>
          <p className="mt-6 max-w-[56ch] text-lg text-soft">
            That is an H100 answering one person with an 8B model. It can calculate far faster than its memory can hand it
            the numbers. Pick your own model and chip, and see how fast it writes and what holds it back.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#simulator" className="btn btn-solid">Try your setup</a>
            <a href="#learn" className="btn">See why it waits</a>
          </div>
        </div>
        <div className="h-[clamp(170px,22vw,290px)]"><TimeWall result={main} /></div>
      </section>

      <section className="wrap section">
        <h2 className="max-w-[22ch]">The same answer, on three machines</h2>
        <p className="mt-4 mb-8 max-w-[66ch] text-soft">
          Each one writes this passage at its estimated real speed, for one user, with the model in FP8.
        </p>
        <TokenRace />
      </section>

      <section className="on-panel">
        <div className="wrap section rise">
          <h2>Questions people ask before they buy</h2>
          <div className="mt-8 divide-y divide-line border-y border-line">
            {QUESTIONS.map((q) => (
              <ScenarioLink key={q.ask} scenario={q.scenario} className="group grid items-baseline gap-x-10 gap-y-2 py-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)_auto]">
                <h3 className="underline-offset-4 group-hover:underline">{q.ask}</h3>
                <span className="text-soft">{q.answer(q.scenario)}</span>
                <span className="font-semibold text-accent">Open this setup</span>
              </ScenarioLink>
            ))}
          </div>
        </div>
      </section>

      <section className="wrap section rise grid items-center gap-8 md:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <div>
          <h2 className="max-w-[20ch]">Every number shows its working</h2>
          <p className="mt-4 max-w-[60ch] text-soft">
            The formulas, the sources for each chip and how the estimates compare with published measurements are all on
            one page, along with what the model leaves out.
          </p>
        </div>
        <div className="flex flex-wrap gap-3 md:justify-end">
          <a href="#method" className="btn">Check the math</a>
          <a href="#hardware" className="btn">Compare the chips</a>
        </div>
      </section>
    </>
  )
}
