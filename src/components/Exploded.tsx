import { useMemo } from 'react'
import { bytes, flops, num, percent, spec } from '../format'
import { DEFAULT_SCENARIO, evaluate } from '../state/scenario'
import { Box, line, poly, Stack } from './iso'

/** How far each layer rises: board, wiring, memory, compute. */
const LIFT = [0, 62, 112, 180]

interface Label { part: string; figure: string; note: string; from: [number, number]; side: -1 | 1 }

/** An H100 that comes apart as it scrolls in, with each layer labelled. */
export function Exploded() {
  const { hardware: hw, estimate: e } = useMemo(() => evaluate(DEFAULT_SCENARIO)[0]!, [])
  const labels: Label[] = [
    { part: 'Compute', figure: flops(e.peakFlops), note: `${percent(e.computeUtilization)} of it in use`, from: [92, -204], side: 1 },
    { part: 'Memory', figure: `${spec(hw.memoryBytes)} of ${hw.memoryLabel}`, note: `${bytes(e.weightBytes + e.kvBytesPerUser)} filled by model and chat`, from: [-128, -126], side: -1 },
    { part: 'The link between them', figure: `${spec(hw.bandwidth)}/s`, note: `${bytes(e.effectiveBandwidth)}/s reached. Most of the wait.`, from: [144, -64], side: 1 },
  ]
  const layer = (i: number) => ({ className: 'apart', style: { transform: `translateY(${-LIFT[i]!}px)` } })
  const stacks = (x: number) => [-70, -16, 38].map((y) => <Stack key={y} x={x} y={y} w={32} d={32} layers={6} gap={6} />)

  const drawing = (
    <>
      <g {...layer(0)}>
        <Box x={-100} y={-100} w={200} d={200} h={9} side="#cbc5b9" />
        {Array.from({ length: 9 }, (_, i) => <path key={i} d={line([-88 + i * 22, -92, 9], [-88 + i * 22, -84, 9]) + line([-88 + i * 22, 84, 9], [-88 + i * 22, 92, 9])} stroke="var(--ink)" strokeWidth="1.1" />)}
      </g>
      <g {...layer(1)}>
        <Box x={-82} y={-82} w={164} d={164} h={5} />
        {[-54, 0, 54].flatMap((y) => [-1, 1].flatMap((side) => [-9, -3, 3, 9].map((o) => (
          <path key={`${y}${side}${o}`} className="flow" d={line([side * 58, y + o, 5], [side * 30, y + o, 5])} stroke="var(--work)" strokeWidth="1.4" />
        ))))}
        <path d={poly([-34, -70, 5], [34, -70, 5], [34, 70, 5], [-34, 70, 5])} fill="none" stroke="var(--ink)" strokeWidth="1" strokeDasharray="3 3" />
      </g>
      <g {...layer(2)}>{stacks(-76)}</g>
      <g {...layer(3)}>
        <Box x={-34} y={-70} w={68} d={140} h={7} />
        {Array.from({ length: 6 * 12 }, (_, i) => {
          const x = -30 + (i % 6) * 10.2
          const y = -66 + Math.floor(i / 6) * 11.1
          // One cell of 72 is already more than the share really in use.
          return <path key={i} d={poly([x, y, 7], [x + 8, y, 7], [x + 8, y + 8.6, 7], [x, y + 8.6, 7])} fill={i === 32 ? 'var(--work)' : '#e7e4dd'} />
        })}
      </g>
      <g {...layer(2)}>{stacks(44)}</g>
    </>
  )

  return (
    <div className="exploded">
      <svg viewBox="-430 -270 860 376" className="block w-full max-lg:hidden" role="img" aria-label="A simplified H100 pulled apart into its board, wiring, memory towers and compute die.">
        {drawing}
        {labels.map((l) => {
          const x = l.side * 214
          return (
            <g key={l.part} className="callout">
              <circle cx={l.from[0]} cy={l.from[1]} r="2.4" fill="var(--ink)" />
              <path d={`M${l.from[0]} ${l.from[1]}H${l.side * 420}`} stroke="var(--ink)" strokeWidth=".8" />
              <text x={l.side < 0 ? -420 : x} y={l.from[1] - 9} fontSize="13.5" fill="var(--ink)">{l.part}</text>
              <text x={l.side < 0 ? -420 : x} y={l.from[1] + 21} fontSize="17" letterSpacing="-.4" fill="var(--ink)">{l.figure}</text>
              <text x={l.side < 0 ? -420 : x} y={l.from[1] + 37} fontSize="10.5" fill="var(--soft)">{l.note}</text>
            </g>
          )
        })}
      </svg>
      <div className="lg:hidden">
        <svg viewBox="-180 -270 360 376" className="mx-auto block w-full max-w-[460px]" aria-hidden="true">{drawing}</svg>
        <dl className="mt-6 border-t border-ink/20">
          {labels.map((l) => (
            <div key={l.part} className="border-b border-ink/20 py-3">
              <dt className="text-soft">{l.part}</dt>
              <dd><span className="num text-2xl">{l.figure}</span><span className="mt-1 block text-soft">{l.note}</span></dd>
            </div>
          ))}
        </dl>
      </div>
      <p className="mx-auto mt-8 max-w-[52ch] text-center">
        The result is {num(e.tokensPerSecondPerUser)} tokens per second. With twice the compute it would be {num(1 / (e.stepSeconds - e.computeSeconds / 2))}. With twice the memory speed, {num(1 / (e.stepSeconds - e.memorySeconds / 2))}.
      </p>
      <p className="mt-2 text-center text-sm text-soft">Simplified drawing. One user, Llama 3.1 8B in FP8, estimated.</p>
    </div>
  )
}
