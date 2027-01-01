/**
 * How many different experts a group of users needs in one step. Everyone picks a few per
 * layer, and some experts are popular, so a group needs fewer than evenly random picks would.
 */
export interface Experts {
  /** Experts in a layer, and how many a token uses. */
  experts: number
  perToken: number
  /**
   * How evenly tokens from different chats spread over the experts: large when every expert is
   * as popular as the next, small when a few get most of the picks. Left out, picks are even.
   */
  evenness?: number
}

/** ln Γ(x), by Stirling's series after stepping up to where it is accurate. */
function lnGamma(x: number): number {
  let shift = 0
  while (x < 10) shift -= Math.log(x++)
  return shift + (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI) + 1 / (12 * x) - 1 / (360 * x ** 3)
}

/**
 * Share of a layer's experts that at least one of the users picked. Each expert has its own
 * popularity, drawn from a beta distribution whose average is the share one token uses. The
 * chance that nobody picked it then has this closed form, with one figure to measure.
 */
export function shareOfExperts({ experts, perToken, evenness }: Experts, users: number): number {
  const one = perToken / experts
  if (evenness === undefined) return 1 - (1 - one) ** users
  const rest = evenness * (1 - one)
  return 1 - Math.exp(lnGamma(rest + users) - lnGamma(rest) + lnGamma(evenness) - lnGamma(evenness + users))
}

/**
 * Our own counts: different experts per layer for groups of 2 to 32, on average over all layers.
 * Nobody publishes them, so tools/experts runs the models from their weights, one layer at a time.
 * "Chats" are 32 everyday questions answered by gpt-oss 20B, which the other two models then read.
 * "Random words" are 16 answers to what speed tests send. People who send nonsense get nonsense
 * back, and that leans on far fewer experts than real conversations do.
 */
export interface ExpertCount extends Required<Experts> {
  model: string
  text: 'chats' | 'random words'
  /** Number of users to different experts in a layer. */
  counted: Readonly<Record<number, number>>
}

export const EXPERT_COUNTS = {
  qwen3: {
    model: 'Qwen3 30B-A3B', text: 'chats', experts: 128, perToken: 8, evenness: 19.1,
    counted: { 2: 15.1, 4: 27.4, 8: 45.8, 16: 68.3, 32: 89.5 },
  },
  gptOss20b: {
    model: 'gpt-oss 20B', text: 'chats', experts: 32, perToken: 4, evenness: 11.6,
    counted: { 2: 7.2, 4: 12, 8: 18, 16: 23.6, 32: 28.2 },
  },
  gptOss120b: {
    model: 'gpt-oss 120B', text: 'chats', experts: 128, perToken: 4, evenness: 22.1,
    counted: { 2: 7.7, 4: 14.3, 8: 25.3, 16: 40.9, 32: 60.5 },
  },
  gptOss20bRandom: {
    model: 'gpt-oss 20B', text: 'random words', experts: 32, perToken: 4, evenness: 1.9,
    counted: { 2: 6, 4: 8.6, 8: 11.8, 16: 15.8 },
  },
  gptOss120bRandom: {
    model: 'gpt-oss 120B', text: 'random words', experts: 128, perToken: 4, evenness: 2.7,
    counted: { 2: 6.4, 4: 10.1, 8: 15.1, 16: 23 },
  },
} as const satisfies Record<string, ExpertCount>
