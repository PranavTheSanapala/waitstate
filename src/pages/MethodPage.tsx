import type { ReactNode } from 'react'
import { Article, type Chapter } from '../components/Article'
import { Out } from '../components/bits'
import { BATCH_SOURCE, FULL_LOAD_SOURCE, GEFORCE_8BIT_SOURCE, GEFORCE_LONG_SOURCE, LLAMA_APPLE_SOURCE, LLAMA_CUDA_SOURCE, M2_ULTRA_SOURCE, MEASURED_SOURCE, RTX4090_SOURCE, RTX5090_SOURCE } from '../engine/calibration'
import { DESKTOP, FITTED, HELD_OUT, Measured, missOf } from '../components/Measured'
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
    id: 'desktop', title: 'On chips at home', figure: <Measured rows={DESKTOP} />,
    body: <>
      <p>At home most people run llama.cpp or an app built on it. It spends longer on each layer than server software, and its “4-bit” files hold about 4.9 bits per weight. The model counts both.</p>
      <p>Those costs were tuned on an <Out href={LLAMA_APPLE_SOURCE}>M4 Max</Out> and an <Out href={RTX5090_SOURCE}>RTX 5090</Out>. The chart shows only results kept out of the tuning, with our worst miss for each chip and format: within {missOf(DESKTOP)}. The GeForce results come from <Out href={LLAMA_CUDA_SOURCE}>two</Out> <Out href={RTX4090_SOURCE}>lists</Out> of community tests, some of them on older versions of llama.cpp. Recent <Out href={GEFORCE_LONG_SOURCE}>tests by one of its developers</Out> run a 4-bit model about 20% faster on an RTX 3090 and 4090 than we estimate.</p>
      <p>The only 8-bit GeForce results we found are <Out href={GEFORCE_8BIT_SOURCE}>from 2023</Out>. Our estimates are up to 12% faster than those, and llama.cpp has sped up since.</p>
      <p>Mixture-of-experts models are rougher, up to a third too fast on an RTX 5090 or a Mac. How much a long chat slows a Mac comes from an <Out href={M2_ULTRA_SOURCE}>M2 Ultra</Out> tested up to 32K tokens, whose speeds are otherwise a check. We found no such test of an M4 Max that we could use.</p>
    </>,
  },
  {
    id: 'range', title: 'Why each speed has a range',
    body: <>
      <p>The simulator stretches each estimate by the worst misses we found on setups like yours: the same number format, the same class of chip, and mixture-of-experts models judged by their own results.</p>
      <p>When chips share a model, the range also covers both measured costs of sharing, which differ by 3×.</p>
      <p>We found too few usable results for the MI355X, Rubin and Groq’s rack, so their ranges cover every miss on this page. A range records past errors. It is not a guarantee.</p>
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
        <li>Splitting a model the way llama.cpp does by default, where cards take turns and a second one adds room but no speed.</li>
        <li>Speed-ups such as speculative decoding, and slowdowns from the server software. On an H100, llama.cpp reached about half the speed shown here.</li>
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
      intro="Speeds for one user are the most reliable. Many users on one GPU come next. Several GPUs, 4-bit formats, mixture-of-experts models and chips nobody has tested are rougher, so every speed in the simulator comes with a range."
      end={
        <div className="mt-16 flex flex-wrap gap-3 border-t border-line pt-10">
          <a href="#simulator" className="btn btn-ink">Try your own numbers</a>
          <a href="#hardware" className="btn">See every chip’s figures</a>
        </div>
      }
    />
  )
}
