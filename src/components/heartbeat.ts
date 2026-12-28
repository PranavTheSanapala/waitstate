export const BEAT_MS = 45_000

/** A request that hangs, as after a laptop wakes, must not stop the ones after it. */
export const TIMEOUT_MS = 10_000

/** One missed check-in is a blip. After two, the number on screen may be wrong, so hide it. */
export const HIDE_AFTER = 2

/**
 * How long to wait before the next check-in. The first retries are quick, so a blip does not
 * drop this visitor from everyone else's count. After that they slow down to one every five
 * minutes, but never stop: a tab left open through an outage must recover by itself.
 */
export function nextBeat(failures: number): number {
  if (failures === 0) return BEAT_MS
  return Math.min(5_000 * 3 ** (failures - 1), 300_000)
}

/** Hosts without the function answer 404 or 405. There is nothing to wait for there. */
export const noCounterHere = (status: number) => status === 404 || status === 405
