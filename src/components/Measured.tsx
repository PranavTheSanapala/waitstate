import { MEASURED, MEASURED_BATCHES, MEASURED_LLAMA_CPP, MEASURED_SERVERS, MEASURED_SHARED_CARDS, predictedBatchMs, predictedLlamaCpp, predictedMs, predictedServerMs, predictedSharedCards } from '../engine/calibration'
import { isDesktop } from '../engine/hardware'
import { MEASURED_FIRST_TOKEN, MEASURED_PROMPT_SPEED, predictedFirstTokenMs, predictedPromptSpeed } from '../engine/promptCalibration'
import { findModel } from '../engine/models'
import { QUANT_LABEL, tokens } from '../format'

interface Row { name: string; note: string; ms: number; predicted: number }

/** One user, and part of what the model was tuned on. */
export const FITTED: Row[] = MEASURED.map((m) => ({ name: findModel(m.model)!.name, note: `${tokens(m.context)}-token chat`, ms: m.ms, predicted: predictedMs(m) }))
/** A model the tuning never saw, from one user to a full batch. */
export const HELD_OUT: Row[] = MEASURED_BATCHES.filter((p) => p.model.id === 'qwen3-8b')
  .map((p) => ({ name: p.users === 1 ? '1 user' : `${p.users} users`, note: '', ms: p.ms, predicted: predictedBatchMs(p) }))

const serverRows = (points: typeof MEASURED_SERVERS): Row[] => points.map((p) => ({
  name: `${p.model.name}, ${QUANT_LABEL[p.quant]}`, note: `${p.hardware.shortName}, ${p.users === 1 ? '1 user' : `${p.users} users`}`,
  ms: p.ms, predicted: predictedServerMs(p),
}))
/** Shrunken models on servers: what set the cost of unpacking, and what checks it. */
export const PACKED_FITTED = serverRows(MEASURED_SERVERS.filter((p) => p.fitted))
export const PACKED_CHECKS = serverRows(MEASURED_SERVERS.filter((p) => !p.fitted && p.quant !== 'fp16' && !p.model.moe))
/** Mixtures of experts, none of them tuned on. */
export const MOE_ONE_USER = serverRows(MEASURED_SERVERS.filter((p) => p.model.moe && p.users === 1))
export const MOE_SHARED = serverRows(MEASURED_SERVERS.filter((p) => p.model.moe && p.users > 1))

const DESKTOP_POINTS = MEASURED_LLAMA_CPP.filter((p) => isDesktop(p.hardware) && !p.model.moe && !p.fitted)
const missed = (p: (typeof DESKTOP_POINTS)[number]) => Math.abs(p.tokensPerSecond / predictedLlamaCpp(p) - 1)
/** Chips at home, kept out of the tuning: the worst result for each chip and format, so the chart flatters nobody. */
export const DESKTOP: Row[] = DESKTOP_POINTS
  .filter((p) => DESKTOP_POINTS.every((q) => q.hardware !== p.hardware || q.quant !== p.quant || missed(q) <= missed(p)))
  .map((p) => ({
    name: `${p.hardware.shortName}, ${QUANT_LABEL[p.quant]}`, note: `${p.model.name}, ${tokens(p.context)}-token chat`,
    ms: 1000 / p.tokensPerSecond, predicted: 1000 / predictedLlamaCpp(p),
  }))

/** Several cards at home, either way of sharing. Results in 4 bits from 2024 are in range.ts but not shown: one card of that age misses as much. */
const sharedRows = (sharing: 'turns' | 'together'): Row[] => MEASURED_SHARED_CARDS
  .filter((p) => p.sharing === sharing && (p.quant === 'fp16' || p.model.id !== '8b' || sharing === 'together'))
  .map((p) => ({
    name: `${p.units} × ${p.hardware.shortName}`, note: `${p.model.name}, ${QUANT_LABEL[p.quant]}, ${tokens(p.context)}-token chat`,
    ms: 1000 / p.tokensPerSecond, predicted: 1000 / predictedSharedCards(p),
  }))
export const CARDS_IN_TURNS = sharedRows('turns')
export const CARDS_TOGETHER = sharedRows('together')

/** Waits for a first word on servers, without the one result that set a figure. */
export const FIRST_WORD: Row[] = MEASURED_FIRST_TOKEN.filter((p) => !p.fitted && p.hardware.id !== 'rtxpro6000').map((p) => ({
  name: `${p.model.name}, ${QUANT_LABEL[p.quant]}`, note: `${p.hardware.shortName}, ${tokens(p.context)}-token prompt`, ms: p.ms, predicted: predictedFirstTokenMs(p),
}))
const HOME_PROMPTS = MEASURED_PROMPT_SPEED.filter((p) => !p.fitted)
const readingOff = (p: (typeof HOME_PROMPTS)[number]) => Math.abs(p.tokensPerSecond / predictedPromptSpeed(p) - 1)
/** At home, the worst result kept out of the tuning for each chip, as time for 1,000 tokens. */
export const FIRST_WORD_HOME: Row[] = HOME_PROMPTS
  .filter((p) => HOME_PROMPTS.every((q) => q.hardware !== p.hardware || readingOff(q) <= readingOff(p)))
  .map((p) => ({
    name: p.hardware.shortName, note: `${p.model.name}, ${p.before === 0 ? 'empty' : `${tokens(p.before)}-token`} chat`,
    ms: 1e6 / p.tokensPerSecond, predicted: 1e6 / predictedPromptSpeed(p),
  }))
const off = (r: Row) => r.predicted / r.ms - 1
/** The largest miss, rounded up to a whole percent. */
export const missOf = (rows: Row[]) => `${Math.ceil(Math.max(...rows.map((r) => Math.abs(off(r)))) * 100)}%`

/** Published latencies beside what the engine says for the same setup. */
export function Measured({ rows, unit = 'Milliseconds per token' }: { rows: Row[]; unit?: string }) {
  const most = Math.max(...rows.flatMap((r) => [r.ms, r.predicted]))
  return (
    <div>
      <div className="mb-5 flex flex-wrap gap-x-6 gap-y-1">
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-ink" />Measured</span>
        <span className="inline-flex items-center gap-2"><span className="size-2.5 bg-work" />Estimated</span>
        <span className="text-soft">{unit}</span>
      </div>
      <div className="grid gap-4">
        {rows.map((r) => (
          <div key={r.name + r.note} className="grid grid-cols-[minmax(0,1fr)_4rem] gap-x-4 gap-y-1.5 sm:grid-cols-[12rem_minmax(0,1fr)_4rem]">
            <div className="max-sm:col-span-2">{r.name}<span className="block text-sm text-soft">{r.note}</span></div>
            <div>
              {([[r.ms, 'text-ink'], [r.predicted, 'text-work']] as const).map(([ms, color]) => (
                <div key={color} className="mb-1 flex items-center">
                  <div className="min-w-0 flex-1"><div className={`slats h-4 ${color}`} style={{ width: `${(ms / most) * 100}%` }} /></div>
                  <span className="mono w-11 text-right">{ms.toFixed(ms < 100 ? 1 : 0)}</span>
                </div>
              ))}
            </div>
            <span className="mono self-center text-right text-soft">{off(r) < 0 ? '−' : '+'}{Math.abs(off(r) * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}
