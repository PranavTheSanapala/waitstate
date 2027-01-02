import type { ReactNode } from 'react'
import { Article, type Chapter } from '../components/Article'
import { Out } from '../components/bits'
import { SharedExperts } from '../components/SharedExperts'
import { BATCH_SOURCE, FASTGPU_RAW_SOURCE, FASTGPU_SCRIPT, FASTGPU_SOURCE, FULL_LOAD_SOURCE, GEFORCE_2026_SOURCE, GEFORCE_8BIT_SOURCE, GEFORCE_LONG_SOURCE, LLAMA_APPLE_SOURCE, LLAMA_CUDA_SOURCE, M2_ULTRA_SOURCE, MEASURED_SOURCE, RTX4090_2025_SOURCE, RTX4090_SOURCE, RTX5090_OS_SOURCE, RED_HAT_SOURCE, RTX5090_SOURCE, SPHERON_SOURCE, TENSOR_SPLIT_SOURCE, TWO_3090_LONG_SOURCE, TWO_3090_SOURCE } from '../engine/calibration'
import { CARDS_IN_TURNS, CARDS_TOGETHER, DESKTOP, FIRST_WORD, FIRST_WORD_HOME, FITTED, HELD_OUT, Measured, missOf, MOE_ONE_USER, MOE_SHARED, PACKED_CHECKS, PACKED_FITTED } from '../components/Measured'
import { OneChanges } from '../components/OneChanges'
import { gain, PROCESSOR_SOURCE, RTX_5090_TESTERS, WINDOWS_TO_LINUX } from '../engine/spread'
import { BANDWIDTH_EFFICIENCY, COMPUTE_EFFICIENCY, DENSE_LAYER_SECONDS, PACKED_LAYER_SECONDS, SPLIT_LAYER_MEASURED_HOME, SPLIT_LAYER_SECONDS, USABLE_MEMORY, WIDEN_SECONDS_PER_WEIGHT } from '../engine/decode'
import { EXPERT_COUNTS, shareOfExperts } from '../engine/experts'
import { PUBLISHED_FILES, predictedGigabytes, type PublishedFile } from '../engine/files'
import { FOUR_BIT_PROMPT_EFFICIENCY, REQUEST_SECONDS } from '../engine/firstToken'
import { findModel } from '../engine/models'
import { percent } from '../format'

const FORMULAS: [ReactNode, ReactNode, string][] = [
  ['Bytes read', 'weights + users × chat length × cache bytes per token', 'Everyone shares one read of the weights. Each chat’s history is read separately.'],
  ['Operations', 'users × (2 × active parameters + attention over the chat)', 'One multiply and one add for each weight a token uses.'],
  ['Time per token', 'bytes ÷ real bandwidth + operations ÷ real compute + a fixed cost per layer', 'Within a layer the two hardly overlap, so their times add up. 4-bit weights on an H100 or H200 add a cost per weight.'],
  ['Speed', '1 ÷ time per token for each user, times users for the total', 'When reading is the longer one, the setup is memory-bound.'],
]

const micro = (seconds: number) => Math.round(seconds * 1e6)
const layerCosts = RTX_5090_TESTERS.map((t) => Math.round(t.layerSeconds * 1e6))

const FORMAT: Record<PublishedFile['format'], string> = { nvfp4: 'NVFP4', mxfp4: 'MXFP4', awq: 'AWQ', fp8: 'FP8' }
const gigabytes = (n: number) => `${n.toFixed(n < 100 ? 1 : 0)} GB`
const worstFile = Math.max(...PUBLISHED_FILES.map((f) => Math.abs(predictedGigabytes(f) / f.gigabytes - 1)))

function Files() {
  return (
    <table className="w-full border-collapse text-left">
      <thead>
        <tr className="border-b border-line text-sm text-soft">
          <th scope="col" className="py-2 pr-3 font-normal">Model file</th>
          <th scope="col" className="py-2 pr-3 text-right font-normal">Published</th>
          <th scope="col" className="py-2 text-right font-normal">Ours</th>
        </tr>
      </thead>
      <tbody>
        {PUBLISHED_FILES.map((f) => (
          <tr key={f.source} className="border-b border-line last:border-b-0">
            <th scope="row" className="py-2.5 pr-3 font-normal"><Out href={f.source}>{findModel(f.model)!.name}, {FORMAT[f.format]}</Out></th>
            <td className="mono py-2.5 pr-3 text-right whitespace-nowrap">{gigabytes(f.gigabytes)}</td>
            <td className="mono py-2.5 text-right whitespace-nowrap">{gigabytes(predictedGigabytes(f))}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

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
      <p>For <Out href={FULL_LOAD_SOURCE}>NVIDIA’s fully loaded servers</Out>, a 70B model on one or two GPUs is within 30%, and a 31B model on Groq chips is within 25%.</p>
      <p>The model was tuned on Llama 3.1 8B from the first source, one 32B run on four GPUs, and <Out href={MEASURED_SOURCE}>one-user tests on an H100 NVL</Out>. It matches the one-user tests within {missOf(FITTED)}, which shows a good fit and not an independent check.</p>
    </>,
  },
  {
    id: 'sizes', title: 'How big a 4-bit model really is', figure: <Files />,
    note: 'Sizes come from the file lists on Hugging Face, looked up in December 2026, some of them in copies saved earlier. Llama 3.3 70B and Qwen3 Coder 30B have the same shape as the models named here.',
    body: <>
      <p>Four bits per weight is not the whole file. Small groups of weights share a scale, which adds half a bit to each weight in NVIDIA’s NVFP4 and less in AMD’s MXFP4 and in AWQ. The model uses NVFP4 on a B200 and Rubin, MXFP4 on an MI355X and AWQ on chips without 4-bit units.</p>
      <p>Files for servers also keep two tables in 16 bits: the one that turns words into numbers and the one that turns them back. Small models feel it most. Llama 3.1 8B averages 6 bits per weight and Llama 3.1 405B 4.6.</p>
      <p>None of this was tuned. It follows from each format’s definition, and lands within {percent(worstFile)} of the files people download. Speeds are a separate matter, and come next.</p>
    </>,
  },
  {
    id: 'packed', title: 'Smaller weights on servers', figure: (
      <div className="grid gap-10">
        <div><h3 className="mb-4">Kept out of the tuning</h3><Measured rows={PACKED_CHECKS} /></div>
        <div><h3 className="mb-4">Used for the tuning: one user</h3><Measured rows={PACKED_FITTED} /></div>
      </div>
    ),
    body: <>
      <p>Weights in 8 or 4 bits have to be unpacked before they are used. On a server that raises the fixed cost of a layer from {micro(DENSE_LAYER_SECONDS)} to about {micro(PACKED_LAYER_SECONDS)} millionths of a second. Until December 2026 we left this out, and our 8-bit speeds for an 8B model on an H100 were 31% too fast.</p>
      <p>The figure comes from a 70B model in 8 bits on three chips, <Out href={SPHERON_SOURCE}>measured by Spheron</Out>. It then matches an 8B model that <Out href={FASTGPU_SOURCE}>FastGPU</Out> timed on an H100 within 3%.</p>
      <p>On an RTX PRO 6000 the same figure holds in 8 and 4 bits, for both companies: every estimate is 4 to 9% too slow. A faster edition of the card exists, but <Out href={FASTGPU_RAW_SOURCE}>FastGPU’s logs</Out> show it rented the same one we list. So the card probably reaches more of its rated memory speed than we give it.</p>
      <p>An H100 can’t calculate in 4 bits, so it first widens every weight it reads. We count {(WIDEN_SECONDS_PER_WEIGHT * 1e12).toFixed(2)} milliseconds for each billion weights. Before January 2027 we left that out, and said 106 tokens per second for a 32B model that FastGPU timed at 78. The same file on an RTX PRO 6000, which has 4-bit units, never showed the gap.</p>
      <p>That cost was set on FastGPU’s result alone. <Out href={RED_HAT_SOURCE}>A second team’s 70B</Out> on an H100 backs it up: we are about 13% too fast in both 4 and 8 bits, so 4 bits no longer stand out. Their software was from 2024, which may explain the rest. An H200 has the same processor, so we give it the same cost, but found no test of one.</p>
    </>,
    note: 'Both companies rent out or compare GPUs. The 70B tested was Llama 3.3, which has the same shape as 3.1. They ran vLLM in November and December 2026. With 16 users, part of the time goes to reading other people’s prompts.',
  },
  {
    id: 'experts', title: 'Mixtures of experts on servers', figure: (
      <div className="grid gap-10">
        <div><h3 className="mb-4">One user</h3><Measured rows={MOE_ONE_USER} /></div>
        <div><h3 className="mb-4">16 users</h3><Measured rows={MOE_SHARED} /></div>
        <SharedExperts />
      </div>
    ),
    body: <>
      <p>These models hold many specialists and use a few of them for each word. None of the results here were used for tuning.</p>
      <p>For one user, the estimates are within {missOf(MOE_ONE_USER)}, and within 9% without the two 4-bit results on an H100, where we are still too fast.</p>
      <p>A group needs more specialists than one person, and the chip has to read them all. How many more depends on whether people pick the same ones. Nobody publishes that, so we counted it ourselves, by running three models from their published weights on everyday questions.</p>
      <p>Some specialists are popular. When 16 people chat with Qwen3 30B-A3B, each layer needs {Math.round(EXPERT_COUNTS.qwen3.counted[16])} of its {EXPERT_COUNTS.qwen3.experts}, where random picks would need {Math.round(EXPERT_COUNTS.qwen3.experts * shareOfExperts({ experts: 128, perToken: 8 }, 16))}. The simulator now uses that count.</p>
      <p>The speed tests turned out to be easier than real chats. <Out href={FASTGPU_SCRIPT}>FastGPU’s script</Out> sends random words, the model answers with more of them, and that text leans on far fewer specialists. With the count for random words, we are at most {missOf(MOE_SHARED)} too fast for 16 users. Before January 2027 we assumed random picks and were up to 51% too slow. Real groups should run slower than such a test says.</p>
    </>,
    note: 'The counts come from 32 chats and 16 random-word answers written by gpt-oss 20B, and the script is in the repository under tools/experts. Qwen3.6 was timed by Spheron and gpt-oss by FastGPU. Spheron also has Qwen3.6 with up to 32 users, but all of them sent the same prompt and so picked the same specialists. We left those out.',
  },
  {
    id: 'desktop', title: 'On chips at home', figure: <Measured rows={DESKTOP} />,
    body: <>
      <p>At home most people run llama.cpp or an app built on it. It spends longer on each layer than server software, and its “4-bit” files hold about 4.9 bits per weight. The model counts both.</p>
      <p>Those costs were tuned on an <Out href={LLAMA_APPLE_SOURCE}>M4 Max</Out> and on GeForce cards from two testers: an <Out href={RTX4090_2025_SOURCE}>RTX 4090</Out> and <Out href={RTX5090_SOURCE}>5090</Out> from one, <Out href={GEFORCE_2026_SOURCE}>a 3090 and a 5090</Out> from the other. The two disagree about the 5090, so the model sits between them.</p>
      <p>The chart shows only results kept out of the tuning, with our worst miss for each chip and format: within {missOf(DESKTOP)}. Most of the large misses are estimates that are too fast for older versions of llama.cpp, in <Out href={RTX4090_SOURCE}>4 bits</Out> and in <Out href={GEFORCE_8BIT_SOURCE}>8 bits</Out>. The 8-bit results are from 2023, the only ones we found.</p>
      <p>Against <Out href={LLAMA_CUDA_SOURCE}>two</Out> <Out href={GEFORCE_LONG_SOURCE}>sets</Out> of 4-bit results from 2025, the estimates are within 11% on an RTX 3090 and 4090. On a 5090 one tester matches and two ran up to a fifth slower than we say. A <Out href={RTX5090_OS_SOURCE}>27B model on a 5090</Out> under Ubuntu in September 2026 is within 2%.</p>
      <p>Mixture-of-experts models are rougher, up to a third too fast in long chats on an RTX 5090 or on a Mac. From an empty chat we are too slow: one 5090 wrote 377 tokens per second where we say 239. How much a long chat slows a Mac comes from an <Out href={M2_ULTRA_SOURCE}>M2 Ultra</Out> tested up to 32K tokens, whose speeds are otherwise a check. We found no such test of an M4 Max that we could use.</p>
    </>,
  },
  {
    id: 'two-cards', title: 'Two cards in one PC', figure: (
      <div className="grid gap-10">
        <div><h3 className="mb-4">Taking turns, llama.cpp’s default</h3><Measured rows={CARDS_IN_TURNS} /></div>
        <div><h3 className="mb-4">Working together</h3><Measured rows={CARDS_TOGETHER} /></div>
      </div>
    ),
    body: <>
      <p>A second card often adds no writing speed. By default llama.cpp gives each card some of the layers, and a card rests while the other works. An 8B model in 16 bits wrote <Out href={RTX4090_SOURCE}>54 tokens per second on one RTX 4090</Out>, 53 on two and 52 on eight. What you gain is room for a bigger model. Long prompts are also read faster, because the first card can start on the next piece.</p>
      <p>Started with <code className="mono">-sm tensor</code>, llama.cpp splits every layer, and the cards work at the same time. That took a 70B model on <Out href={TWO_3090_LONG_SOURCE}>two RTX 3090s</Out> from 19.5 to 31.9 tokens per second, and a 32B model from <Out href={TWO_3090_SOURCE}>35 to 60</Out>. Its makers call it experimental, and it does not run every model.</p>
      <p>Until January 2027 we assumed cards always work together. Now you choose, and taking turns is where the simulator starts. None of these results were used for tuning.</p>
      <p>Together, cards must swap results on every layer. One tester lost about {micro(SPLIT_LAYER_MEASURED_HOME.fast)} millionths of a second each time and <Out href={TENSOR_SPLIT_SOURCE}>another, eight months earlier,</Out> up to {micro(SPLIT_LAYER_MEASURED_HOME.slow)}. We use {micro(SPLIT_LAYER_SECONDS)}, the figure we already had for servers, and the range covers both. Small models can lose by it: that second tester’s 8B was slower on two cards than others get from one.</p>
      <p>A mixture of experts is the weak spot. gpt-oss 120B on four cards was up to half as fast again in our estimate as in the test.</p>
    </>,
    note: 'The 2024 table also has an 8B in 4 bits, where we are 26 to 33% too fast on two to eight cards, and 20% on one. Everything here was measured on RTX 3090s and 4090s, with one user.',
  },
  {
    id: 'first-word', title: 'How long until the first word', figure: (
      <div className="grid gap-10">
        <div><h3 className="mb-4">On servers, kept out of the tuning</h3><Measured rows={FIRST_WORD} unit="Milliseconds to the first word" /></div>
        <div><h3 className="mb-4">At home: the worst result we kept out, for each chip</h3><Measured rows={FIRST_WORD_HOME} unit="Milliseconds to read 1,000 tokens" /></div>
      </div>
    ),
    body: <>
      <p>Before it writes, a chip reads your whole chat. All of its words can be read together, so here the limit is usually compute, not memory. That is why a Mac can write at a good speed and still make you wait over a minute for a long chat.</p>
      <p>The wait is two operations per active weight for each token, plus attention over everything before it, plus one read of the weights. On servers we add {(REQUEST_SECONDS * 1000).toFixed(0)} ms for handling the request. We assume nothing was kept from earlier. Most chat programs do keep it, and then only your new message has to be read.</p>
      <p>On an H100 and H200 we tuned nothing for this, and a dense model of 8B to 70B lands within 17%. gpt-oss 120B took 56 ms where we say 35.</p>
      <p>The B200 in 4 bits is the weak spot. The one test we found waited 2.5 to 6 times as long as we say. An RTX PRO 6000 reaches {percent(FOUR_BIT_PROMPT_EFFICIENCY)} of its 4-bit compute on a prompt, and we assumed the B200 does too. The simulator’s range covers the gap.</p>
      <p>At home, llama.cpp reads the prompt. Its speed was tuned on <Out href={RTX4090_2025_SOURCE}>an RTX 4090</Out> and <Out href={RTX5090_SOURCE}>a 5090</Out> with up to 32,768 tokens, and on <Out href={LLAMA_APPLE_SOURCE}>an M4 Max</Out> with 512. How much a long chat slows a Mac comes from <Out href={M2_ULTRA_SOURCE}>an M2 Ultra</Out>. A mixture of experts uses a GeForce badly: it gets about a quarter of the speed its size suggests.</p>
    </>,
    note: 'Server results are for prompts of about 1,000 random words, one user, from Spheron and FastGPU. We found none for long prompts except on the B200, and none for several server GPUs. Two RTX 3090s working together read a prompt 1.32 times as fast as one, and we use that for any number of cards.',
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
    id: 'same-card', title: 'Why your PC may be faster or slower', figure: <OneChanges />,
    body: <>
      <p>Two people ran the same 7B file on an <Out href={LLAMA_CUDA_SOURCE}>RTX 5090</Out>. One got 249 tokens per second and the other 300. The chart shows what a single change was worth when one person tested it on one card.</p>
      <p>Check first what else is using the card. On <Out href={RTX5090_OS_SOURCE}>one Windows PC</Out> a chat app took more than a third of a 5090’s speed while it was writing, and over a quarter when it sat idle. Its owner had first blamed Windows. With the app closed, Ubuntu was only about {Math.round(gain(WINDOWS_TO_LINUX) * 100)}% faster, and part of that may be the different program used there.</p>
      <p>Power is not the reason on a 5090: a third less of it cost 1%. An RTX 3090 held to 250 W does lose speed. The processor matters little too. <Out href={PROCESSOR_SOURCE}>Nine of them</Out> with an RTX 4090 were about 5% apart.</p>
      <p>What the slow 5090s share is a longer pause on each layer: {layerCosts[2]} to {layerCosts[0]} millionths of a second for three testers, against {layerCosts[5]} to {layerCosts[3]} for the other three. It is the same for a 1B model and a 32B one, so small models lose the most. We don’t know what causes it, or whether those testers had other apps open. One of the slow testers has a 4090 on the same kind of processor, and that card runs as fast as we expect.</p>
      <p>If your card is well below the estimate, run <code className="mono">nvidia-smi</code> before you load a model. It should show close to 0% in use. If not, close browsers, chat apps and anything else with a window that moves. Then update llama.cpp.</p>
    </>,
    note: 'The Windows (WSL) result is from vLLM. The two at the top are from Ollama running directly on it.',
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
        <li>Other people’s prompts. Reading them slows everyone’s writing a little, and a busy server may make you queue.</li>
        <li>Differences in how chips are linked. Sharing a model costs a fixed time per layer, whatever the cable or slot.</li>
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
