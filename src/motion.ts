import { useEffect, useRef, useState, type RefObject } from 'react'

export const prefersStill = () => matchMedia('(prefers-reduced-motion: reduce)').matches

/**
 * Follows a number smoothly. Moves on a log scale when both ends allow it, because
 * speeds here span four orders of magnitude.
 */
export function useTween(target: number, from = target, ms = 600): number {
  const [value, setValue] = useState(prefersStill() ? target : from)
  const shown = useRef(value)
  useEffect(() => {
    const start = shown.current
    const set = (v: number) => setValue((shown.current = v))
    if (start === target || !Number.isFinite(target) || !Number.isFinite(start) || prefersStill()) {
      set(target)
      return
    }
    const log = start > 0 && target > 0
    let frame = 0
    const began = performance.now()
    const step = (now: number) => {
      const t = Math.min(1, Math.max(0, (now - began) / ms))
      const eased = 1 - (1 - t) ** 3
      set(t === 1 ? target : log ? start * (target / start) ** eased : start + (target - start) * eased)
      if (t < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [target, ms])
  return value
}

/** True while the element is on screen. */
export function useOnScreen(ref: RefObject<Element | null>): boolean {
  const [on, setOn] = useState(false)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setOn(entry!.isIntersecting), { threshold: 0.25 })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [ref])
  return on
}
