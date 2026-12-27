import { useEffect, useRef, useState, useSyncExternalStore, type RefObject } from 'react'

const reduced = matchMedia('(prefers-reduced-motion: reduce)')
export const prefersStill = () => reduced.matches

/** The same, but follows the setting if it changes while the page is open. */
export const useStill = () => useSyncExternalStore((changed) => {
  reduced.addEventListener('change', changed)
  return () => reduced.removeEventListener('change', changed)
}, prefersStill)

/**
 * Follows a number smoothly. Moves on a log scale when both ends allow it, because
 * speeds here span four orders of magnitude.
 */
export function useTween(target: number, ms = 600): number {
  const [value, setValue] = useState(target)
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

/** True while at least this share of the element is on screen. */
export function useOnScreen(ref: RefObject<Element | null>, share = 0.25): boolean {
  const [on, setOn] = useState(false)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setOn(entry!.isIntersecting), { threshold: share })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [ref, share])
  return on
}
