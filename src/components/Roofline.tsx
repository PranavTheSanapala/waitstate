import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { estimateDecode } from '../engine/decode'
import { flops, num } from '../format'
import type { RigResult } from '../state/scenario'

const COLORS = ['var(--rig-1)', 'var(--rig-2)', 'var(--rig-3)']
const M = { top: 34, right: 18, bottom: 52, left: 62 }

const compact = (v: number) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1000 ? `${v / 1000}K` : String(v))
const powers = (lo: number, hi: number) => Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i))

/** Where the workload lands as users are added, up to the memory limit. */
function batchPath(r: RigResult): { x: number; y: number }[] {
  const max = Math.min(r.estimate.maxUsers, 4096)
  if (max < 1) return []
  const n = 48
  return Array.from({ length: n + 1 }, (_, i) => {
    const e = estimateDecode({ ...r.workload, users: Math.max(1, Math.round(max ** (i / n))) })
    return { x: e.intensity, y: e.achievedFlops }
  })
}

export function Roofline({ results }: { results: RigResult[] }) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(900)
  const [hover, setHover] = useState<number | null>(null)

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry!.contentRect.width)))
    observer.observe(box.current!)
    return () => observer.disconnect()
  }, [])

  const paths = useMemo(() => results.map(batchPath), [results])
  const height = width < 560 ? 320 : 400

  const xs = [...paths.flat().map((p) => p.x), ...results.flatMap((r) => [r.estimate.intensity, r.estimate.ridge * 4])]
  const ys = [
    ...paths.flat().map((p) => p.y),
    ...results.flatMap((r) => [r.estimate.peakFlops, ...(r.estimate.fits ? [r.estimate.achievedFlops] : [])]),
  ].map((y) => y / 1e12)
  const x0 = Math.min(0, Math.floor(Math.log10(Math.min(...xs))))
  const x1 = Math.ceil(Math.log10(Math.max(...xs)))
  const y0 = Math.floor(Math.log10(Math.min(...ys)))
  const y1 = Math.ceil(Math.log10(Math.max(...ys) * 1.3))
  const px = (v: number) => M.left + ((Math.log10(v) - x0) / (x1 - x0)) * (width - M.left - M.right)
  const py = (tera: number) => height - M.bottom - ((Math.log10(tera) - y0) / (y1 - y0)) * (height - M.top - M.bottom)

  const roofAt = (r: RigResult, x: number) => Math.min(r.estimate.ridge * r.estimate.effectiveBandwidth, r.estimate.effectiveBandwidth * x)
  const roofPath = (r: RigResult) => {
    // Start each slope where it enters the plot, so low-bandwidth chips do not run below it.
    const from = Math.max(10 ** x0, (10 ** y0 * 1e12) / r.estimate.effectiveBandwidth)
    return [from, r.estimate.ridge, 10 ** x1].map((x, i) => `${i ? 'L' : 'M'}${px(x)} ${py(roofAt(r, x) / 1e12)}`).join('')
  }

  const pointer = (clientX: number) => {
    const left = clientX - box.current!.getBoundingClientRect().left
    const t = (left - M.left) / (width - M.left - M.right)
    setHover(t >= 0 && t <= 1 ? 10 ** (x0 + t * (x1 - x0)) : null)
  }
  const step = width < 560 ? 2 : 1

  return (
    <div>
      <div className="mb-2 flex flex-wrap gap-x-6 gap-y-1">
        {results.map((r, i) => (
          <span key={i} className="inline-flex items-center gap-2 font-medium">
            <span className="size-3 rounded-[3px]" style={{ background: COLORS[i] }} />
            {r.label}
          </span>
        ))}
        <span className="text-soft">Line: the ceiling. Marker: your setup. Pale band: where it moves as you add users.</span>
      </div>
      <div
        ref={box}
        className="relative touch-pan-y"
        onPointerMove={(e) => pointer(e.clientX)}
        onPointerDown={(e) => pointer(e.clientX)}
        onPointerLeave={() => setHover(null)}
      >
        <svg width={width} height={height} className="block" role="img"
          aria-label="Roofline chart: operations per second against operations per byte read, both on log scales. The comparison table below has the numbers.">
          {powers(y0, y1).map((v, i) => (
            <g key={v}>
              <line x1={M.left} x2={width - M.right} y1={py(v)} y2={py(v)} stroke="var(--line)" />
              {i % ((y1 - y0) > 6 ? 2 : 1) === 0 && (
                <text x={M.left - 8} y={py(v) + 4} textAnchor="end" fontSize="12" fontFamily="var(--font-mono)" fill="var(--soft)">{compact(v)}</text>
              )}
            </g>
          ))}
          {powers(x0, x1).filter((_, i) => i % step === 0).map((v) => (
            <text key={v} x={px(v)} y={height - M.bottom + 20} textAnchor="middle" fontSize="12" fontFamily="var(--font-mono)" fill="var(--soft)">{compact(v)}</text>
          ))}
          <text x="0" y="16" fontSize="12" fontFamily="var(--font-mono)" fill="var(--soft)">Speed, in trillion operations per second</text>
          <text x={width - M.right} y={height - 8} textAnchor="end" fontSize="12" fontFamily="var(--font-mono)" fill="var(--soft)">Work done per byte read</text>

          {hover !== null && <line x1={px(hover)} x2={px(hover)} y1={M.top} y2={height - M.bottom} stroke="var(--soft)" />}
          {results.map((r, i) => (
            <path key={i} className="glide" d={roofPath(r)} style={{ d: `path("${roofPath(r)}")` } as CSSProperties} fill="none" stroke={COLORS[i]} strokeWidth="2" strokeLinejoin="round" />
          ))}
          {results.map((_, i) => {
            if (paths[i]!.length === 0) return null
            const d = paths[i]!.map((p, j) => `${j ? 'L' : 'M'}${px(p.x)} ${py(p.y / 1e12)}`).join('')
            return (
              <path key={i} className="glide" d={d} style={{ d: `path("${d}")` } as CSSProperties}
                fill="none" stroke={COLORS[i]} strokeWidth="9" opacity=".28" strokeLinecap="round" strokeLinejoin="round" />
            )
          })}
          {results.map((r, i) => r.estimate.fits && (
            <rect key={i} className="glide" x="-6" y="-14" width="12" height="28" rx="4"
              style={{ transform: `translate(${px(r.estimate.intensity)}px, ${py(r.estimate.achievedFlops / 1e12)}px)` }}
              fill={COLORS[i]} stroke="#fff" strokeWidth="2" />
          ))}
        </svg>
        {hover !== null && (
          <div
            className="pointer-events-none absolute top-8 z-10 rounded-lg border border-line bg-white px-3 py-2 text-sm shadow-lg"
            style={width < 560 ? { left: 0, right: 0 } : px(hover) > width / 2 ? { right: width - px(hover) + 12 } : { left: px(hover) + 12 }}
          >
            <div className="font-medium">{num(hover)} operations per byte</div>
            {results.map((r, i) => (
              <div key={i} className="flex items-center gap-2 sm:whitespace-nowrap">
                <span className="size-2.5 flex-none" style={{ background: COLORS[i] }} />
                {r.label}: up to {flops(roofAt(r, hover))}, {hover < r.estimate.ridge ? 'memory' : 'compute'} limits
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
