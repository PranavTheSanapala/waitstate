import { useEffect, useRef } from 'react'
import { takesTurns } from '../engine/decode'
import { useStill } from '../motion'
import { percent, seconds } from '../format'
import type { RigResult } from '../state/scenario'
import { Van } from './Van'

const DOOR = 392

/**
 * One decode step as a kitchen: memory is the store, the chip is the chef. The
 * van's trip and the chef's cooking take their true shares of the step.
 */
export function Kitchen({ result }: { result: RigResult }) {
  const { estimate: e, hardware, workload } = result
  const van = useRef<SVGGElement>(null)
  const pan = useRef<SVGGElement>(null)
  const hand = useRef<SVGGElement>(null)
  const steam = useRef<SVGGElement>(null)

  const still = useStill()
  const sram = hardware.memoryKind === 'sram'
  const start = sram ? 250 : 118
  const delivery = Math.max(0.04, Math.min(0.9, e.memorySeconds / e.stepSeconds))
  const cooking = Math.max(0.04, Math.min(1, e.computeSeconds / e.stepSeconds))
  // Real steps run from microseconds to seconds. Squeeze them into 1.4 to 7 s so
  // faster chips still look faster.
  const duration = Math.min(7, Math.max(1.4, 4.4 + 1.3 * Math.log10(e.stepSeconds / 0.003)))
  const slowdown = Number((duration / e.stepSeconds).toPrecision(2))

  useEffect(() => {
    if (still) return
    const timing = { duration: duration * 1000, iterations: Infinity }
    const at = (x: number) => `translate(${x}px, 0)`
    const runs = [
      van.current?.animate([
        { transform: at(start), opacity: 1, offset: 0 },
        { transform: at(start), opacity: 1, offset: 1 - delivery },
        { transform: at(DOOR - 92), opacity: 1, offset: 0.97 },
        { transform: at(DOOR - 92), opacity: 1, offset: 0.985 },
        { transform: at(DOOR - 92), opacity: 0, offset: 1 },
      ], timing),
      // The chef cooks what came last time, and only then does the van set off.
      pan.current?.animate([
        { transform: 'rotate(0deg)', offset: 0 },
        { transform: 'rotate(-14deg)', offset: cooking * 0.3 },
        { transform: 'rotate(6deg)', offset: cooking * 0.7 },
        { transform: 'rotate(0deg)', offset: cooking },
        { transform: 'rotate(0deg)', offset: 1 },
      ], timing),
      hand.current?.animate([{ transform: 'rotate(0deg)' }, { transform: 'rotate(360deg)' }], timing),
      steam.current?.animate([
        { opacity: 1, offset: 0 },
        { opacity: 1, offset: cooking * 0.95 },
        { opacity: 0, offset: Math.min(1, cooking + 0.02) },
        { opacity: 0, offset: 1 },
      ], timing),
    ]
    return () => runs.forEach((r) => r?.cancel())
  }, [duration, delivery, cooking, start, still])

  const busy = e.computingShare
  const chips = hardware.chipsPerUnit * result.rig.units
  const idleLanes = hardware.sharding === 'pipeline' ? Math.max(0, chips - workload.users) : 0
  const waitsOnMemory = e.bound === 'memory'

  return (
    <figure className="m-0">
      <svg viewBox="0 18 720 270" className="block w-full" role="img"
        aria-label={`Memory drawn as a store and the chip as a chef. The chef cooks ${percent(busy)} of the time.`}>
        <rect y="226" width="720" height="74" fill="#f1f0ec" />
        <path d="M0 226h720" stroke="var(--ink)" strokeWidth="1.5" />

        {/* The store: stacked memory far away, or a pantry beside the stove. */}
        {sram ? (
          <g>
            <rect x="180" y="86" width="104" height="140" rx="3" fill="#fff" stroke="var(--ink)" strokeWidth="1.5" />
            {[0, 1, 2].map((r) => [0, 1, 2].map((c) => (
              <rect key={`${r}${c}`} x={190 + c * 30} y={96 + r * 42} width="24" height="30" rx="2" fill="#e4e1da" />
            )))}
          </g>
        ) : (
          <g>
            {[0, 1, 2, 3, 4, 5].map((i) => (
              <g key={i}>
                <rect x="20" y={204 - i * 25} width="98" height="22" rx="2" fill="#fff" stroke="var(--ink)" strokeWidth="1.5" />
                <rect x="28" y={211 - i * 25} width="46" height="8" rx="1" fill="#cfcac0" />
              </g>
            ))}
          </g>
        )}
        <text x={sram ? 180 : 20} y={sram ? 72 : 66} fontSize="15" fontFamily="var(--font-mono)" fill="var(--ink)">
          {hardware.memoryLabel}
        </text>

        {/* The road. */}
        <path d={`M20 262H${DOOR + 300}`} stroke="#bdb8ae" strokeWidth="2" strokeDasharray="18 14" />

        {/* The van carrying weights. */}
        <g ref={van} style={{ transform: `translate(${(start + DOOR - 92) / 2}px, 0)` }}>
          <Van y={168} />
        </g>

        {/* The kitchen: awning, chef, stove. */}
        <rect x={DOOR} y="40" width="308" height="186" fill="#fff" stroke="var(--ink)" strokeWidth="1.5" />
        {Array.from({ length: 11 }, (_, i) => (
          <path key={i} d={`M${DOOR + i * 28} 26h28v24a14 14 0 0 1-28 0z`} fill={i % 2 ? '#fff' : '#2b2923'} stroke="var(--ink)" strokeWidth="1.5" />
        ))}
        {/* One order ticket per user, up to seven. */}
        <path d="M530 84h156" stroke="var(--ink)" strokeWidth="4" strokeLinecap="round" />
        {Array.from({ length: Math.min(7, workload.users) }, (_, i) => (
          <path key={i} d={`M${535 + i * 21} 82h16v28l-4-4-4 4-4-4-4 4z`} fill="#fff" stroke="var(--ink)" strokeWidth="1.5" />
        ))}
        {/* The clock turns once per step. */}
        <circle cx="424" cy="104" r="19" fill="#fff" stroke="var(--ink)" strokeWidth="1.8" />
        <g ref={hand} style={{ transformOrigin: '424px 104px' }}>
          <path d="M424 104v-12" stroke="var(--ink)" strokeWidth="1.8" strokeLinecap="round" />
        </g>
        <g>
          <path d="M452 226v-52q0-28 34-28t34 28v52z" fill="#fff" stroke="var(--ink)" strokeWidth="1.8" />
          <path d="M486 152v74" stroke="var(--ink)" strokeWidth="2" />
          <circle cx="486" cy="124" r="21" fill="#fff" stroke="var(--ink)" strokeWidth="1.8" />
          <path d="M466 113q-15-7-7-20 7-11 18-5 9-10 20 0 13-4 17 7 4 12-8 18z" fill="#fff" stroke="var(--ink)" strokeWidth="1.8" strokeLinejoin="round" />
          <circle cx="479" cy="125" r="2.4" fill="var(--ink)" />
          <circle cx="494" cy="125" r="2.4" fill="var(--ink)" />
          <path d="M480 134q6 4 12 0" fill="none" stroke="var(--ink)" strokeWidth="2" strokeLinecap="round" />
        </g>
        <rect x="556" y="176" width="126" height="50" rx="5" fill="var(--ink)" />
        <circle cx="580" cy="202" r="6" fill="#fff" />
        <circle cx="602" cy="202" r="6" fill="#fff" />
        <rect x="622" y="192" width="48" height="22" rx="3" fill="#fff" />
        <g ref={steam}>
          {[602, 622, 642].map((x) => (
            <path key={x} d={`M${x} 146q-8-9 0-18t0-18`} fill="none" stroke="var(--work)" strokeWidth="4" strokeLinecap="round" />
          ))}
        </g>
        <g ref={pan} style={{ transformOrigin: '560px 166px' }}>
          <path d="M510 166h78" stroke="var(--ink)" strokeWidth="7" strokeLinecap="round" />
          <path d="M582 158h80l-9 17h-62z" fill="var(--work)" stroke="var(--ink)" strokeWidth="1.5" strokeLinejoin="round" />
        </g>
      </svg>

      <figcaption className="mt-3 max-w-[68ch] text-soft">
        {waitsOnMemory
          ? <>Each token needs {seconds(e.memorySeconds)} of deliveries and {seconds(e.computeSeconds)} of cooking.</>
          : <>Deliveries take {seconds(e.memorySeconds)} per token, cooking takes {seconds(e.computeSeconds)}.</>}
        {e.overheadSeconds > 0 && <> {e.widenSeconds > 0 ? 'Starting each layer and widening the 4-bit weights' : 'Getting started on each layer'} takes {seconds(e.overheadSeconds)} more.</>}
        {idleLanes > 0 && <> The rack is {chips} such kitchens in a line, and {idleLanes} of them have no order to cook with this few users.</>}
        {takesTurns(workload) && <> The {chips} cards do this one after another, each with its own layers, so {chips === 2 ? 'one is' : `${chips - 1} are`} always resting.</>}
        {' '}Shown about {slowdown.toLocaleString('en-US')}× slower than real life.
      </figcaption>
    </figure>
  )
}
