import { MAX_USERS } from './scenario'

/** The users slider is logarithmic: ten steps double the number of users. */
export const stepFromUsers = (users: number): number => Math.round(Math.log2(users) * 10)

/**
 * Low steps round to the same whole number of users. Moving the slider always
 * changes the count, or the arrow keys would get stuck there.
 */
export function usersFromStep(step: number, current: number): number {
  const users = Math.min(MAX_USERS, Math.round(2 ** (step / 10)))
  const before = stepFromUsers(current)
  if (users !== current || step === before) return users
  return Math.min(MAX_USERS, Math.max(1, current + (step > before ? 1 : -1)))
}
