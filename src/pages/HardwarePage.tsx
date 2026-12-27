import { useMemo, useState } from 'react'
import { Out, ScenarioLink, Segment } from '../components/bits'
import { calculationsPerWeight } from '../engine/decode'
import { HARDWARE, type HardwareSpec, type Precision } from '../engine/hardware'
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
  memory: 'What one unit can hold. The Groq figure is a full rack of 256 chips.',
  compute: 'Peak 8-bit calculations for one chip. It matters only once memory keeps up.',
  lopsided: 'Calculations the chip could do while one 8-bit weight arrives. One user needs 2, so anything above that is idle.',
}

export function HardwarePage() {
  const [quant, setQuant] = useState<Precision>('fp8')
  const [sort, setSort] = useState<SortKey>('bandwidth')
  const cells = useMemo(() => HARDWARE.map((h) => ({
    h,
    row: MODELS.map((m) => {
      const scenario: Scenario = { modelId: m.id, quant, rigs: [{ hardwareId: h.id, units: 1 }], users: 1, context: 4096, efficiency: null }
      return { m, scenario, e: evaluate(scenario)[0]!.estimate }
    }),
  })), [quant])
  const { of, show } = SORTS[sort]
  const ranked = [...HARDWARE].sort((a, b) => of(b) - of(a))
  const top = of(ranked[0]!)

  return (
    <>
      <section className="on-brand">
        <div className="wrap pt-12 pb-14 sm:pt-16">
          <h1 className="max-w-[18ch]">Nine chips, six models, one user</h1>
          <p className="mt-5 max-w-[60ch] text-lg text-soft">
            Estimated tokens per second on one unit with a 4K-token chat. Pick any cell to open it in the simulator.
          </p>
        </div>
      </section>

      <section className="wrap section">
        <div className="mb-5 max-w-80"><Segment name="matrix-quant" legend="Quantization" options={PRECISIONS} value={quant} onChange={setQuant} /></div>
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label="Speeds for every chip and model">
          <table className="w-full min-w-[880px] border-separate border-spacing-1 text-left tabular-nums">
            <thead>
              <tr>
                <th scope="col" className="sticky left-0 z-10 bg-page py-2 pr-3 font-semibold">Chip</th>
                {MODELS.map((m) => <th key={m.id} scope="col" className="px-2 py-2 align-bottom font-semibold">{m.name}</th>)}
              </tr>
            </thead>
            <tbody>
              {cells.map(({ h, row }) => (
                <tr key={h.id}>
                  <th scope="row" className="sticky left-0 z-10 bg-page pr-3 font-semibold whitespace-nowrap">{h.shortName}</th>
                  {row.map(({ m, e, scenario }) => {
                    // Deeper blue is faster, on a log scale from 3 to 3,000 tok/s.
                    const heat = Math.min(1, Math.max(0, Math.log10(e.tokensPerSecondPerUser / 3) / 3))
                    return (
                      <td key={m.id} className="p-0">
                        <ScenarioLink
                          scenario={scenario}
                          label={`${m.name} on ${h.shortName}: ${e.fits ? `${num(e.tokensPerSecondPerUser)} tokens per second` : `needs ${e.unitsNeeded}`}`}
                          className={`block rounded-md px-3 py-2.5 transition-transform hover:scale-[1.05] ${e.fits ? '' : 'border border-dashed border-line text-soft'}`}
                          // White text needs the darker half of the ramp, ink the lighter half.
                          {...(e.fits ? { style: { background: `color-mix(in oklab, var(--cell-high) ${Math.round(12 + heat * 88)}%, var(--raised))`, color: heat > 0.8 ? '#fff' : 'var(--ink)' } } : {})}
                        >
                          {e.fits ? <span className="big text-xl">{num(e.tokensPerSecondPerUser)}</span> : `needs ${e.unitsNeeded}`}
                        </ScenarioLink>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-soft">Deeper blue is faster. A dashed cell means one unit is too small, and says how many it would take.</p>
      </section>

      <section className="on-panel">
        <div className="wrap section">
          <h2>What sets them apart</h2>
          <div className="mt-6 max-w-[640px]">
            <Segment name="sort" legend="Rank chips by" options={(Object.keys(SORTS) as SortKey[]).map((k) => [k, SORTS[k].label] as const)} value={sort} onChange={setSort} />
          </div>
          <p className="mt-4 mb-8 max-w-[70ch] text-soft">{EXPLAIN[sort]}</p>
          <div className="grid gap-3">
            {ranked.map((h) => (
              <div key={h.id} className="grid items-center gap-x-4 gap-y-1 sm:grid-cols-[8.5rem_minmax(0,1fr)]">
                <span className="font-semibold">{h.shortName}</span>
                <div className="flex items-center gap-3">
                  <div className="slats h-7 min-w-2 text-[#8ea0ff]" style={{ width: `${(of(h) / top) * 72}%` }} />
                  <span className="big text-xl whitespace-nowrap">{show(h)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="wrap section rise">
        <h2>Where the figures come from</h2>
        <ul className="mt-6 divide-y divide-line border-y border-line">
          {HARDWARE.map((h) => (
            <li key={h.id} className="grid gap-x-8 gap-y-1 py-4 md:grid-cols-[14rem_minmax(0,1fr)]">
              <span className="font-semibold">{h.name}</span>
              <span>
                {bytes(h.memoryBytes)} of {h.memoryLabel} at {spec(h.bandwidth)}/s{h.chipsPerUnit > 1 && ' per chip'}.{' '}
                {h.sources.map((s, i) => <span key={s.url}>{i > 0 && ', '}<Out href={s.url}>{s.label}</Out></span>)}
                {h.note && <span className="block max-w-[80ch] text-soft">{h.note}</span>}
              </span>
            </li>
          ))}
        </ul>
      </section>
    </>
  )
}
