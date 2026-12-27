import type { Precision } from './engine/hardware'

export const QUANT_LABEL: Record<Precision, string> = { fp16: 'FP16', fp8: 'FP8', fp4: 'INT4' }

/** Two or three significant digits: the model is not accurate enough for more. */
export function num(n: number): string {
  if (!Number.isFinite(n)) return '∞'
  if (n >= 1e6) return `${trim(n / 1e6)}M`
  if (n >= 1000) return Math.round(Number(n.toPrecision(3))).toLocaleString('en-US')
  return trim(n)
}
const trim = (n: number) => String(Number(n.toPrecision(n >= 100 ? 3 : 2)))

export function bytes(n: number): string {
  if (n >= 1e12) return `${trim(n / 1e12)} TB`
  if (n >= 1e9) return `${trim(n / 1e9)} GB`
  return `${trim(n / 1e6)} MB`
}

export function seconds(s: number): string {
  if (s >= 1) return `${trim(s)} s`
  if (s >= 1e-3) return `${trim(s * 1e3)} ms`
  return `${trim(s * 1e6)} µs`
}

export function flops(n: number): string {
  if (n >= 1e18) return `${trim(n / 1e18)} EFLOPS`
  if (n >= 1e15) return `${trim(n / 1e15)} PFLOPS`
  return `${trim(n / 1e12)} TFLOPS`
}

/** Shares near 0 or 100 keep the digits that matter: 99.7%, not 100%. */
export function percent(share: number): string {
  const p = share * 100
  if (p <= 0 || p >= 100) return `${Math.round(p)}%`
  const edge = Math.min(p, 100 - p)
  if (edge < 0.01) return p < 50 ? '<0.01%' : '>99.99%'
  return `${p.toFixed(edge < 0.1 ? 2 : edge < 10 ? 1 : 0)}%`
}

export const tokens = (n: number): string => (n >= 1024 ? `${trim(n / 1024)}K` : String(n))
