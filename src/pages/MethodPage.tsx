import type { ReactNode } from 'react'
import { Article, type Chapter } from '../components/Article'
import { Out } from '../components/bits'
import { MEASURED_SOURCE } from '../engine/calibration'
import { Measured, WORST_MISS } from '../components/Measured'
import { DENSE_EFFICIENCY, MOE_EFFICIENCY, USABLE_MEMORY } from '../engine/decode'
import { percent } from '../format'

const FORMULAS: [ReactNode, ReactNode, string][] = [
  ['Bytes read', 'weights + users × chat length × cache bytes per token', 'Everyone shares one read of the weights. Each chat’s history is read separately.'],
  ['Operations', 'users × (2 × active parameters + attention over the chat)', 'One multiply and one add for each weight a token uses.'],
  ['Time per token', 'the longer of bytes ÷ real bandwidth and operations ÷ peak compute', 'Reading and computing overlap, so the slower one sets the pace.'],
  ['Speed', '1 ÷ time per token for each user, times users for the total', 'When reading is the longer one, the setup is memory-bound.'],
]

const CHAPTERS: Chapter[] = [
  {
    id: 'measured', title: 'Against real measurements', figure: <Measured />,
    body: <>
      <p>The tests were <Out href={MEASURED_SOURCE}>run on an H100 NVL</Out> in 16-bit. The estimates land within {WORST_MISS}, but the two bandwidth shares were tuned to these same tests, so this shows a good fit and not an independent check.</p>
      <p>One result played no part in the tuning: a 31B model on Groq chips. The estimate came within 25% of it.</p>
    </>,
  },
  {
    id: 'model', title: 'The model',
    body: <p>Every speed on this site comes from four lines of arithmetic, run in your browser.</p>,
    figure: (
      <dl className="divide-y divide-line">
        {FORMULAS.map(([term, formula, why], i) => (
          <div key={i} className="grid gap-x-8 gap-y-1 py-4 first:pt-0 last:pb-0 sm:grid-cols-[9rem_minmax(0,1fr)]">
            <dt className="font-medium">{term}</dt>
            <dd><span className="mono text-[14px]!">{formula}</span><span className="mt-1 block text-soft">{why}</span></dd>
          </div>
        ))}
      </dl>
    ),
  },
  {
    id: 'bandwidth', title: 'Real bandwidth, not rated',
    body: <>
      <p>Chips never reach their rated memory speed. The model uses {percent(DENSE_EFFICIENCY)} of the rated figure for ordinary models and {percent(MOE_EFFICIENCY)} for mixture-of-experts models, which rests on a single test. You can change it under Fine-tune in the simulator.</p>
      <p>The simulator’s chart is a <Out href="https://fanout.sh/blog/roofline-model-ai-inference">roofline model</Out> drawn with that real bandwidth.</p>
    </>,
  },
  {
    id: 'left-out', title: 'What it leaves out',
    body: (
      <ul className="grid list-disc gap-2.5 pl-5">
        <li>Reading the prompt. These are writing speeds only.</li>
        <li>Traffic between chips. Several GPUs are treated as one bigger GPU, so expect less in practice.</li>
        <li>Speed-ups such as speculative decoding, and slowdowns from the server software.</li>
        <li>Chips without 4-bit units still compute INT4 weights in a wider format. Chat histories stay in 16 bits.</li>
        <li>{percent(1 - USABLE_MEMORY)} of memory is set aside for the server itself.</li>
      </ul>
    ),
  },
]

export function MethodPage() {
  return (
    <Article
      title="The math, and how far to trust it" chapters={CHAPTERS}
      intro="Speeds for one user are the most reliable. Speeds for many users or several GPUs are rougher estimates."
      end={
        <div className="mt-16 flex flex-wrap gap-3 border-t border-line pt-10">
          <a href="#simulator" className="btn btn-ink">Try your own numbers</a>
          <a href="#hardware" className="btn">See every chip’s figures</a>
        </div>
      }
    />
  )
}
