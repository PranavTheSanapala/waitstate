import { useEffect, useRef } from 'react'
import { calculationsPerWeight } from '../engine/decode'
import { findHardware } from '../engine/hardware'
import { findModel } from '../engine/models'
import { useStill } from '../motion'

const MODEL = findModel('8b')!
/** One dot stands for ten million weights, so an 8B model is about 800 dots. */
export const DOTS = Math.round(MODEL.totalParams / 1e7)
/** Calculations an H100 could do while one weight arrives. */
export const SLOTS = Math.round(calculationsPerWeight(findHardware('h100')!, 'fp8'))

interface Dot { x: number; y: number; at: number; seed: number }

/** Three pictures drawn with the same dots: the full read, the narrow way in, the idle chip. */
export function Bottleneck({ step }: { step: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const current = useRef(step)
  const still = useStill()
  const redraw = useRef(() => {})
  useEffect(() => {
    current.current = step
    redraw.current()
  }, [step])

  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d')!
    const dots: Dot[] = Array.from({ length: Math.max(DOTS, SLOTS) }, (_, i) => ({ x: -1, y: -1, at: i / DOTS, seed: Math.abs(Math.sin(i * 91.7) * 43758.5) % 1 }))
    let w = 0
    let h = 0
    let frame = 0
    let visible = false
    const style = getComputedStyle(canvas)
    const ink = style.getPropertyValue('--ink')
    const work = style.getPropertyValue('--work')
    const wait = '#b3aea3'

    const grid = (i: number, n: number) => {
      const cols = Math.ceil(Math.sqrt((n * w) / h))
      const rows = Math.ceil(n / cols)
      const cell = Math.min(w / cols, h / rows)
      return { x: (w - cols * cell) / 2 + ((i % cols) + 0.5) * cell, y: (h - rows * cell) / 2 + (Math.floor(i / cols) + 0.5) * cell, cell }
    }

    const draw = (now: number, settle: boolean) => {
      const t = now / 1000
      ctx.clearRect(0, 0, w, h)
      const mode = current.current
      const gate = w * 0.56
      const slot = Math.max(9, h * 0.035)
      if (mode === 1) {
        ctx.strokeStyle = ink
        ctx.lineWidth = 1.5
        ctx.beginPath()
        ctx.moveTo(gate, 0); ctx.lineTo(gate, h / 2 - slot); ctx.moveTo(gate, h / 2 + slot); ctx.lineTo(gate, h)
        ctx.stroke()
      }
      const read = settle ? 0.62 : (t / 3.2) % 1.12
      for (let i = 0; i < dots.length; i++) {
        if (mode !== 2 && i >= DOTS) break
        const d = dots[i]!
        let x: number
        let y: number
        let size: number
        let color = ink
        let snap = false
        if (mode === 0) {
          const g = grid(i, DOTS)
          ;({ x, y } = g)
          size = g.cell * 0.36
          const passed = read - d.at
          color = passed > 0 && passed < 0.05 ? work : passed > 0 ? ink : wait
        } else if (mode === 1) {
          // A crowd waits on the left; one thin line gets through at a steady rate.
          const p = (d.at + (settle ? 0.3 : t * 0.045)) % 1
          size = 2.6
          if (p < 0.86) {
            const q = p / 0.86
            const spread = (1 - q) ** 0.55
            x = gate * (0.02 + 0.96 * q ** 0.8) + (d.seed - 0.5) * 16 * spread
            y = h / 2 + (((d.seed * 7919) % 1) - 0.5) * (h * 0.94 * spread + slot)
          } else {
            const q = (p - 0.86) / 0.14
            x = gate + q * (w - gate)
            y = h / 2 + (((d.seed * 7919) % 1) - 0.5) * slot
            color = work
            snap = true
          }
          if (Math.abs(d.x - x) > w * 0.4 && p < 0.02) { d.x = x; d.y = y }
        } else {
          if (i >= SLOTS) { d.x += (w / 2 - d.x) * 0.02; continue }
          const g = grid(i, SLOTS)
          ;({ x, y } = g)
          size = g.cell * 0.72
          const pair = settle ? 212 : Math.floor(t * 1.4) * 97 % (SLOTS - 1)
          color = i === pair || i === pair + 1 ? work : '#dedad1'
        }
        const ease = settle || snap || d.x < 0 ? 1 : 0.1 + d.seed * 0.06
        d.x += (x - d.x) * ease
        d.y += (y - d.y) * ease
        ctx.fillStyle = color
        ctx.fillRect(d.x - size / 2, d.y - size / 2, size, size)
      }
    }
    const loop = (now: number) => { draw(now, false); frame = requestAnimationFrame(loop) }
    const run = () => {
      cancelAnimationFrame(frame)
      if (!w) return
      if (still) draw(0, true)
      else if (visible) frame = requestAnimationFrame(loop)
    }
    redraw.current = () => { if (still) run() }
    const resize = new ResizeObserver(() => {
      const ratio = Math.min(2, devicePixelRatio || 1)
      w = canvas.clientWidth
      h = canvas.clientHeight
      canvas.width = Math.round(w * ratio)
      canvas.height = Math.round(h * ratio)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      run()
    })
    resize.observe(canvas)
    const seen = new IntersectionObserver(([entry]) => { visible = entry!.isIntersecting; run() })
    seen.observe(canvas)
    return () => { cancelAnimationFrame(frame); resize.disconnect(); seen.disconnect() }
  }, [still])

  const label = ['Every weight in the model, read from first to last', 'A crowd of weights squeezing through one narrow opening', `${SLOTS} calculation slots with two in use`][step]
  return <canvas ref={ref} className="block aspect-[4/3] w-full" role="img" aria-label={label} />
}
