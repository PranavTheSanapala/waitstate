import type { ReactNode } from 'react'
import { Article, type Chapter } from '../components/Article'
import { Out } from '../components/bits'
import { BATCH_SOURCE, FULL_LOAD_SOURCE, MEASURED_SOURCE } from '../engine/calibration'
import { FITTED, HELD_OUT, Measured, missOf } from '../components/Measured'
import { BANDWIDTH_EFFICIENCY, COMPUTE_EFFICIENCY, USABLE_MEMORY } from '../engine/decode'
import { percent } from '../format'

const FORMULAS: [ReactNode, ReactNode, string][] = [
  ['Bytes read', 'weights + users × chat length × cache bytes per token', 'Everyone shares one read of the weights. Each chat’s history is read separately.'],
  ['Operations', 'users × (2 × active parameters + attention over the chat)', 'One multiply and one add for each weight a token uses.'],
  ['Time per token', 'bytes ÷ real bandwidth + operations ÷ real compute + a fixed cost per layer', 'Within a layer the two hardly overlap, so their times add up.'],
  ['Speed', '1 ÷ time per token for each user, times users for the total', 'When reading is the longer one, the setup is memory-bound.'],
]

const CHAPTERS: Chapter[] = [
  {
    id: 'measured', title: 'Against real measurements', figure: (
      <div className="grid gap-10">
        <div><h3 className="mb-4">Kept out of the tuning: Qwen3 8B on one H100</h3><Measured rows={HELD_OUT} /></div>
        <div><h3 className="mb-4">Used for the tuning: one user on an H100 NVL</h3><Measured rows={FITTED} /></div>
      </div>
    ),
    body: <>
      <p>The fairest test uses results the model never saw. For <Out href={BATCH_SOURCE}>1 to 64 users on one H100</Out>, the estimates for Qwen3 8B land within {missOf(HELD_OUT)}. A small mixture-of-experts model is within 30%.</p>
      <p>For <Out href={FULL_LOAD_SOURCE}>NVIDIA’s fully loaded servers</Out>, a 70B model on one or two GPUs is within 25%, and so is a 31B model on Groq chips.</p>
      <p>The model was tuned on Llama 3.1 8B from the first source, one 32B run on four GPUs, and <Out href={MEASURED_SOURCE}>one-user tests on an H100 NVL</Out>. It matches the one-user tests within {missOf(FITTED)}, which shows a good fit and not an independent check.</p>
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
      <p>Chips never reach their rated memory speed. The model uses {percent(BANDWIDTH_EFFICIENCY)} of the rated figure, and {percent(COMPUTE_EFFICIENCY)} of rated compute. You can change the first under Fine-tune in the simulator.</p>
      <p>The simulator’s chart is a <Out href="https://fanout.sh/blog/roofline-model-ai-inference">roofline model</Out> drawn with that real bandwidth.</p>
    </>,
  },
  {
    id: 'left-out', title: 'What it leaves out',
    body: (
      <ul className="grid list-disc gap-2.5 pl-5">
        <li>Reading the prompt. These are writing speeds only.</li>
        <li>Differences in how chips are linked. Sharing a model costs a fixed time per layer, taken from one test on four H100s.</li>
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
      intro="Speeds for one user are the most reliable. Many users on one GPU come next. Several GPUs, mixture-of-experts models and other vendors’ chips are rougher estimates."
      end={
        <div className="mt-16 flex flex-wrap gap-3 border-t border-line pt-10">
          <a href="#simulator" className="btn btn-ink">Try your own numbers</a>
          <a href="#hardware" className="btn">See every chip’s figures</a>
        </div>
      }
    />
  )
}
