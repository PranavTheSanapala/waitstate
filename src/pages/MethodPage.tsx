import type { ReactNode } from 'react'
import { Out } from '../components/bits'
import { MEASURED, MEASURED_SOURCE, predictedMs } from '../engine/calibration'
import { DENSE_EFFICIENCY, MOE_EFFICIENCY, USABLE_MEMORY } from '../engine/decode'
import { findModel } from '../engine/models'
import { percent, tokens } from '../format'

const FORMULAS: [ReactNode, ReactNode, string][] = [
  ['Bytes read', 'weights + users × chat length × cache bytes per token', 'Everyone shares one read of the weights. Each chat’s history is read separately.'],
  ['Operations', 'users × (2 × active parameters + attention over the chat)', 'One multiply and one add for each weight a token uses.'],
  ['Time per token', 'the longer of bytes ÷ real bandwidth and operations ÷ peak compute', 'Reading and computing overlap, so the slower one sets the pace.'],
  ['Speed', '1 ÷ time per token for each user, times users for the total', 'When reading is the longer one, the setup is memory-bound.'],
]

export function MethodPage() {
  const rows = MEASURED.map((m) => ({ ...m, name: findModel(m.model)!.name, predicted: predictedMs(m) }))
  const most = Math.max(...rows.flatMap((r) => [r.ms, r.predicted]))
  return (
    <>
      <section className="on-brand">
        <div className="wrap pt-12 pb-14 sm:pt-16">
          <h1 className="max-w-[18ch]">The math, and how far to trust it</h1>
          <p className="mt-5 max-w-[60ch] text-lg text-soft">
            Four lines of arithmetic, run in your browser. Speeds for one user are the most reliable. Speeds for many users or several GPUs are estimates nobody has checked.
          </p>
        </div>
      </section>

      <section className="wrap section">
        <h2>The model</h2>
        <dl className="mt-6 divide-y divide-line border-y border-line">
          {FORMULAS.map(([term, formula, why], i) => (
            <div key={i} className="grid gap-x-8 gap-y-1 py-5 md:grid-cols-[11rem_minmax(0,1fr)]">
              <dt><h3>{term}</h3></dt>
              <dd><span className="text-lg font-semibold">{formula}</span><span className="block text-soft">{why}</span></dd>
            </div>
          ))}
        </dl>
        <p className="mt-6 max-w-[72ch]">
          The simulator’s chart is a <Out href="https://fanout.sh/blog/roofline-model-ai-inference">roofline model</Out> drawn with the bandwidth a chip really reaches.
          That is {percent(DENSE_EFFICIENCY)} of the rated figure for ordinary models and {percent(MOE_EFFICIENCY)} for mixture-of-experts models. You can change it under Fine-tune.
        </p>
      </section>

      <section className="on-panel">
        <div className="wrap section grid gap-x-14 gap-y-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
          <div>
            <h2>Against real measurements</h2>
            <p className="mt-4 max-w-[54ch] text-soft">
              Milliseconds per token for one user, <Out href={MEASURED_SOURCE}>measured on an H100 NVL</Out> in 16-bit. The estimates land within 5%,
              but the two bandwidth shares were tuned to these same tests, so this shows a good fit and not an independent check.
            </p>
            <p className="mt-3 max-w-[54ch] text-soft">
              One result played no part in the tuning: a 31B model on Groq chips. The estimate came within 25% of it.
            </p>
          </div>
          <div>
            <div className="mb-5 flex gap-6">
              <span className="inline-flex items-center gap-2"><span className="size-3 rounded-[3px] bg-lit" />Measured</span>
              <span className="inline-flex items-center gap-2"><span className="size-3 rounded-[3px] bg-[#8ea0ff]" />Estimated</span>
            </div>
            <div className="grid gap-5">
              {rows.map((r) => (
                <div key={`${r.model}-${r.context}`}>
                  <div className="mb-1.5">{r.name}, {tokens(r.context)} tokens</div>
                  {[[r.ms, 'text-lit'], [r.predicted, 'text-[#8ea0ff]']].map(([ms, color]) => (
                    <div key={color} className="mb-1 flex items-center gap-3">
                      <div className={`slats h-4 ${color}`} style={{ width: `${(Number(ms) / most) * 80}%` }} />
                      <span className="tabular-nums whitespace-nowrap">{Number(ms).toFixed(1)} ms</span>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="wrap section rise">
        <h2>What it leaves out</h2>
        <ul className="mt-5 grid max-w-[76ch] list-disc gap-2.5 pl-5">
          <li>Reading the prompt. These are writing speeds only.</li>
          <li>Traffic between chips. Several GPUs are treated as one bigger GPU, so expect less in practice.</li>
          <li>Speed-ups such as speculative decoding, and slowdowns from the server software.</li>
          <li>Chips without 4-bit units still compute INT4 weights in a wider format. Chat histories stay in 16 bits.</li>
          <li>{percent(1 - USABLE_MEMORY)} of memory is set aside for the server itself.</li>
          <li>The {percent(MOE_EFFICIENCY)} share for mixture-of-experts models rests on a single test.</li>
        </ul>
        <p className="mt-6"><a className="link" href="#hardware">See the figures and sources for every chip</a></p>
      </section>
    </>
  )
}
