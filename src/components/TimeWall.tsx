import { useEffect, useRef } from 'react'
import { createWall, type Wall, type WallView } from '../brand/wall'
import { percent } from '../format'
import type { RigResult } from '../state/scenario'

/** One token's worth of chip time, cut into slats. White slats compute, black ones wait. */
function toView({ estimate: e }: RigResult): WallView {
  const busy = e.fits ? e.computeUtilization : 0
  return {
    height: (i) => 0.62 + 0.07 * Math.sin(i * 1.7) + 0.05 * Math.sin(i * 0.37),
    // A sliver stays visible however small the share is.
    lit: (i, n) => Math.max(i === 0 && e.fits ? 0.3 : 0, busy * n - i),
    // Steps run from microseconds to seconds; this keeps faster chips visibly faster.
    sweep: e.fits ? Math.min(6000, Math.max(900, 3000 + 1000 * Math.log10(e.stepSeconds / 0.003))) : null,
  }
}

export function TimeWall({ result }: { result: RigResult }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const wall = useRef<Wall | null>(null)
  const latest = useRef(result)
  latest.current = result

  useEffect(() => {
    wall.current = createWall(canvas.current!, toView(latest.current))
    return () => wall.current?.destroy()
  }, [])
  useEffect(() => wall.current?.update(toView(result)), [result])

  const busy = result.estimate.computeUtilization
  return (
    <canvas
      ref={canvas}
      className="block h-full w-full"
      role="img"
      aria-label={result.estimate.fits
        ? `A wall of slats showing the chip’s time for one token: ${percent(busy)} computing, ${percent(1 - busy)} waiting.`
        : 'A wall of black slats: nothing is running.'}
    />
  )
}
