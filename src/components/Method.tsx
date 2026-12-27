import { USABLE_MEMORY } from '../engine/decode'
import { percent } from '../format'
import type { RigResult } from '../state/scenario'

const A = ({ href, children }: { href: string; children: string }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>

export function Method({ results }: { results: RigResult[] }) {
  const hardware = [...new Map(results.map((r) => [r.hardware.id, r.hardware])).values()]
  return (
    <footer className="on-red grain">
      <div className="wrap grid gap-10 py-12 lg:grid-cols-2">
        <div className="max-w-[68ch]">
          <h2 className="mb-4 text-[clamp(36px,4vw,56px)]">How it’s worked out</h2>
          <div className="grid gap-4">
            <p>
              To write one token for everyone, the chip reads all the weights once, plus every user’s saved history (the KV cache),
              and does two operations per weight for each user. The slower of the two sets the speed.
            </p>
            <p>
              Chips never reach their rated bandwidth. {percent(0.8)} is what one-user tests on an H100 show for three ordinary
              models (<A href="https://arxiv.org/abs/2609.12923">measurements</A>). Mixture-of-experts models get {percent(0.4)}, from a single test.
              Other chips are assumed to do as well.
            </p>
            <p>
              The chart follows the <A href="https://fanout.sh/blog/roofline-model-ai-inference">roofline model</A>, using that real bandwidth.
            </p>
          </div>
        </div>
        <div className="max-w-[68ch]">
          <h2 className="mb-4 text-[clamp(36px,4vw,56px)]">What it leaves out</h2>
          <ul className="grid list-disc gap-2 pl-5">
            <li>Reading the prompt. These are writing speeds only.</li>
            <li>Traffic between chips. Several GPUs are treated as one bigger GPU, so expect less in practice.</li>
            <li>Speed-ups such as speculative decoding, and slowdowns from the server software. Results for many users are the least certain.</li>
            <li>Chips without 4-bit units still compute INT4 weights in a wider format. The histories stay in 16 bits.</li>
            <li>{percent(1 - USABLE_MEMORY)} of memory is set aside for the server itself.</li>
          </ul>
          <h2 className="mt-8 mb-3 text-3xl">Hardware figures</h2>
          <ul className="grid gap-2">
            {hardware.map((h) => (
              <li key={h.id}>
                <span className="font-semibold">{h.name}:</span>{' '}
                {h.sources.map((s, i) => <span key={s.url}>{i > 0 && ', '}<A href={s.url}>{s.label}</A></span>)}.{h.note && ` ${h.note}`}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </footer>
  )
}
