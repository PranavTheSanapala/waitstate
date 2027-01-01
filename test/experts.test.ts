import { describe, expect, it } from 'vitest'
import { EXPERT_COUNTS, shareOfExperts, type ExpertCount } from '../src/engine/experts'

const counts: ExpertCount[] = Object.values(EXPERT_COUNTS)
const even = ({ experts, perToken }: ExpertCount, users: number) => shareOfExperts({ experts, perToken }, users) * experts

describe('experts a group needs', () => {
  it.each(counts)('matches the count for $model on $text', (c) => {
    for (const [users, counted] of Object.entries(c.counted)) {
      // One figure describes every group size: closely in chats, more roughly for random words.
      expect(Math.abs((shareOfExperts(c, Number(users)) * c.experts) / counted - 1)).toBeLessThan(c.text === 'chats' ? 0.03 : 0.1)
      expect(counted).toBeLessThan(even(c, Number(users)))
    }
  })

  it.each(counts)('gives one user of $model exactly their own, and never more than all', (c) => {
    expect(shareOfExperts(c, 1) * c.experts).toBeCloseTo(c.perToken, 6)
    expect(shareOfExperts(c, 1_000_000)).toBeLessThanOrEqual(1)
    expect(shareOfExperts(c, 100)).toBeGreaterThan(shareOfExperts(c, 99))
  })

  it('comes down to even picks when every expert is as popular', () => {
    expect(shareOfExperts({ experts: 128, perToken: 8, evenness: 1e7 }, 16)).toBeCloseTo(shareOfExperts({ experts: 128, perToken: 8 }, 16), 4)
  })
})
