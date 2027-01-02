import { useMemo, useState } from 'react'
import { Out, ScenarioLink, Segment } from '../components/bits'
import { calculationsPerWeight } from '../engine/decode'
import { findHardware, HARDWARE, type HardwareSpec, type Precision } from '../engine/hardware'
import { MODELS } from '../engine/models'
import { bytes, flops, num, QUANT_LABEL, spec } from '../format'
import { evaluate, type Scenario } from '../state/scenario'

const PRECISIONS = (['fp16', 'fp8', 'fp4'] as Precision[]).map((q) => [q, QUANT_LABEL[q]] as const)
const rated = (h: HardwareSpec) => h.flops.fp8 ?? h.flops.fp16!

const SORTS = {
  bandwidth: { label: 'Memory speed', of: (h: HardwareSpec) => h.bandwidth, show: (h: HardwareSpec) => `${spec(h.bandwidth)}/s` },
  memory: { label: 'Memory size', of: (h: HardwareSpec) => h.memoryBytes * h.chipsPerUnit, show: (h: HardwareSpec) => spec(h.memoryBytes * h.chipsPerUnit) },
  compute: { label: 'Compute', of: rated, show: (h: HardwareSpec) => flops(rated(h)) },
  lopsided: { label: 'Imbalance', of: (h: HardwareSpec) => calculationsPerWeight(h, 'fp8'), show: (h: HardwareSpec) => `${num(calculationsPerWeight(h, 'fp8'))}×` },
} as const
type SortKey = keyof typeof SORTS

const EXPLAIN: Record<SortKey, string> = {
  bandwidth: 'How fast one chip can read its own memory. For one user this decides the speed.',
  memory: `What one unit can hold. The Groq figure is a full rack of ${findHardware('groq-rack')!.chipsPerUnit} chips.`,
  compute: 'Peak 8-bit calculations for one chip. It matters only once memory keeps up.',
  lopsided: 'Calculations the chip could do while one 8-bit weight arrives. One user needs 2, so anything above that is idle.',
}

export function HardwarePage() {
  const [quant, setQuant] = useState<Precision>('fp8')
  const [sort, setSort] = useState<SortKey>('bandwidth')
  const cells = useMemo(() => HARDWARE.map((h) => ({
    h,
    row: MODELS.map((m) => {
      const scenario: Scenario = { modelId: m.id, quant, rigs: [{ hardwareId: h.id, units: 1 }], users: 1, context: 4096, efficiency: null, sharing: 'turns' }
      return { m, scenario, e: evaluate(scenario)[0]!.estimate }
    }),
  })), [quant])
  const { of, show } = SORTS[sort]
  const ranked = [...HARDWARE].sort((a, b) => of(b) - of(a))
  const top = of(ranked[0]!)
  const floor = of(ranked.at(-1)!) / 2

  return (
    <div className="wrap pt-10 pb-24 sm:pt-16">
      <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-6">
        <div>
          <h1 className="text-[clamp(38px,5vw,64px)]!">Which chip writes fastest?</h1>
          <p className="mt-4 max-w-[58ch] text-lg text-soft">Estimated tokens per second for one user with a 4K-token chat, on one unit of each. Pick any cell to open it in the simulator.</p>
        </div>
        <div className="w-full sm:w-72"><Segment name="matrix-quant" legend="Quantization" options={PRECISIONS} value={quant} onChange={setQuant} /></div>
      </div>

      <div className="window relative mt-9">
        <div className="pointer-events-none absolute inset-y-0 right-0 z-20 w-12 bg-gradient-to-l from-white lg:hidden" />
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Speeds for every chip and model">
          <table className="w-full min-w-[900px] border-collapse text-left">
            <thead>
              <tr className="border-b border-line">
                <th scope="col" className="mono sticky left-0 z-10 bg-white py-3 pr-3 pl-5 font-normal text-soft">Chip</th>
                {MODELS.map((m) => <th key={m.id} scope="col" className="mono px-4 py-3 align-bottom font-normal text-soft">{m.name}</th>)}
              </tr>
            </thead>
            <tbody>
              {[...cells].sort((a, b) => b.row[0]!.e.tokensPerSecondPerUser - a.row[0]!.e.tokensPerSecondPerUser).map(({ h, row }) => (
                <tr key={h.id} className="border-b border-line last:border-b-0">
                  <th scope="row" className="sticky left-0 z-10 bg-white pr-3 pl-5 font-medium whitespace-nowrap">{h.shortName}</th>
                  {row.map(({ m, e, scenario }) => (
                    <td key={m.id} className="p-0">
                      <ScenarioLink scenario={scenario}
                        label={`${m.name} on ${h.shortName}: ${e.fits ? `${num(e.tokensPerSecondPerUser)} tokens per second` : `needs ${e.unitsNeeded}`}`}
                        className="group block px-4 py-3 transition-colors hover:bg-[#f4f2ee]">
                        {e.fits ? <span className="num text-xl">{num(e.tokensPerSecondPerUser)}</span> : <span className="text-soft">needs {e.unitsNeeded}</span>}
                        {/* Log scale from 3 to 20,000 tok/s, because the range is that wide. */}
                        <span className="mt-2 block h-1.5 bg-[#eceae5]"><span className="slats bar block h-full text-ink group-hover:text-work" style={{ width: e.fits ? `${Math.min(100, Math.max(3, (Math.log10(e.tokensPerSecondPerUser / 3) / Math.log10(20000 / 3)) * 100))}%` : 0 }} /></span>
                      </ScenarioLink>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="mt-4 text-sm text-soft">The bars use a log scale, so each step to the right is a multiple. “Needs 2” means one unit is too small to hold the model.</p>

      <section className="mt-24 grid gap-x-16 gap-y-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
        <div>
          <h2>What sets them apart</h2>
          <p className="mt-4 max-w-[42ch] text-soft">{EXPLAIN[sort]}</p>
        </div>
        <div>
          <Segment name="sort" legend="Rank chips by" options={(Object.keys(SORTS) as SortKey[]).map((k) => [k, SORTS[k].label] as const)} value={sort} onChange={setSort} />
          {/* Rows keep their place in the page and slide to their new rank. */}
          <ol className="relative mt-6 border-t border-line [--row:64px] sm:[--row:52px]" style={{ height: `calc(var(--row) * ${HARDWARE.length})` }}>
            {HARDWARE.map((h) => {
              const rank = ranked.indexOf(h)
              return (
                <li key={h.id} className="absolute inset-x-0 grid h-(--row) grid-cols-[1fr_auto] content-center items-center gap-x-4 gap-y-1 border-b border-line transition-transform duration-700 ease-(--ease) sm:grid-cols-[10rem_minmax(0,1fr)_7.5rem]"
                  style={{ transform: `translateY(calc(var(--row) * ${rank}))` }}>
                  <span><span className="mono mr-3 text-soft">{rank + 1}</span>{h.shortName}</span>
                  <div className="max-sm:order-last max-sm:col-span-2"><div className={`slats bar h-3 sm:h-4 ${rank === 0 ? 'text-work' : 'text-ink'}`} style={{ width: `${(Math.log(of(h) / floor) / Math.log(top / floor)) * 100}%` }} /></div>
                  <span className="mono text-right">{show(h)}</span>
                </li>
              )
            })}
          </ol>
          <p className="mt-3 text-sm text-soft">Log scale, like the table above.</p>
        </div>
      </section>

      <section className="mt-24">
        <h2>Where the figures come from</h2>
        <ul className="mt-8 border-t border-line">
          {HARDWARE.map((h) => (
            <li key={h.id} className="grid gap-x-8 gap-y-1 border-b border-line py-4 md:grid-cols-[14rem_minmax(0,1fr)_minmax(0,1fr)]">
              <span className="font-medium">{h.name}</span>
              <span>
                {bytes(h.memoryBytes)} of {h.memoryLabel} at {spec(h.bandwidth)}/s{h.chipsPerUnit > 1 && ' per chip'}
                {h.note && <span className="mt-1 block max-w-[60ch] text-sm text-soft">{h.note}</span>}
              </span>
              <span className="flex flex-wrap content-start gap-x-5 gap-y-1 md:justify-end">{h.sources.map((s) => <Out key={s.url} href={s.url}>{s.label}</Out>)}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
