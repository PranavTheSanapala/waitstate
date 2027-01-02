import type { ReactNode } from 'react'
import { BANDWIDTH_EFFICIENCY, type CardSharing } from '../engine/decode'
import { HARDWARE, type Precision } from '../engine/hardware'
import { CUSTOM_MAX_B, CUSTOM_MIN_B, findModel, MODELS } from '../engine/models'
import { percent, QUANT_LABEL, tokens } from '../format'
import { canShare, CONTEXT_STEPS, MAX_RIGS, MAX_USERS, type Rig, type Scenario } from '../state/scenario'
import { Segment } from './bits'
import { stepFromUsers, usersFromStep } from '../state/usersSlider'

interface Props {
  scenario: Scenario
  onChange: (patch: Partial<Scenario>) => void
}

const HINT: Record<Precision, string> = {
  fp16: 'Full quality, 2 bytes per weight',
  fp8: 'Half the size, almost the same quality',
  fp4: 'About a third of the size, some quality lost',
}

const SHARING: Record<CardSharing, string> = {
  turns: 'How llama.cpp starts by default. More cards add room, not writing speed.',
  together: 'Needs llama.cpp’s -sm tensor option, which is experimental and does not run every model.',
}

function Field({ label, htmlFor, value, children }: { label: string; htmlFor: string; value?: string; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-3">
        <label htmlFor={htmlFor} className="font-medium">{label}</label>
        {value && <span className="mono text-soft">{value}</span>}
      </div>
      {children}
    </div>
  )
}

export function RigPicker({ rig, id, label, onChange }: { rig: Rig; id: string; label: string; onChange: (rig: Rig) => void }) {
  const hw = HARDWARE.find((h) => h.id === rig.hardwareId)!
  const counts = [1, 2, 4, 8].filter((n) => n <= hw.maxUnits)
  if (!counts.includes(rig.units)) counts.push(rig.units)
  return (
    <div className="flex gap-2">
      <select
        id={id}
        aria-label={label}
        className="control flex-1"
        value={rig.hardwareId}
        onChange={(e) => onChange({ hardwareId: e.target.value, units: 1 })}
      >
        {HARDWARE.map((h) => <option key={h.id} value={h.id}>{h.name}</option>)}
      </select>
      <select
        id={`${id}-units`}
        aria-label={`${label}: how many`}
        className="control !w-[68px] flex-none"
        value={rig.units}
        onChange={(e) => onChange({ ...rig, units: Number(e.target.value) })}
      >
        {counts.sort((a, b) => a - b).map((n) => <option key={n} value={n}>× {n}</option>)}
      </select>
    </div>
  )
}

export function Controls({ scenario: s, onChange }: Props) {
  const model = findModel(s.modelId)!
  const custom = !MODELS.some((m) => m.id === s.modelId)
  const billions = model.totalParams / 1e9
  const efficiency = s.efficiency ?? BANDWIDTH_EFFICIENCY
  const setRig = (i: number, rig: Rig) => onChange({ rigs: s.rigs.map((r, j) => (j === i ? rig : r)) })
  const contextIndex = CONTEXT_STEPS.reduce<number>(
    (best, step, i) => (Math.abs(step - s.context) < Math.abs(CONTEXT_STEPS[best]! - s.context) ? i : best), 0)

  return (
    <form className="grid content-start gap-3.5" onSubmit={(e) => e.preventDefault()}>
      <Field label="Model" htmlFor="model" value={custom ? `${billions}B` : undefined}>
        <select
          id="model"
          className="control"
          value={custom ? 'custom' : s.modelId}
          onChange={(e) => onChange({ modelId: e.target.value === 'custom' ? `${Math.max(1, Math.round(billions))}b-custom` : e.target.value })}
        >
          {MODELS.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          <option value="custom">Custom size…</option>
        </select>
        {custom && (
          <input
            type="range"
            aria-label="Model size in billions of parameters"
            min={0}
            max={100}
            value={(Math.log(billions / CUSTOM_MIN_B) / Math.log(CUSTOM_MAX_B / CUSTOM_MIN_B)) * 100}
            step="any"
            onChange={(e) => {
              const size = CUSTOM_MIN_B * (CUSTOM_MAX_B / CUSTOM_MIN_B) ** (Number(e.target.value) / 100)
              onChange({ modelId: `${Number(size.toPrecision(2))}b-custom` })
            }}
          />
        )}
      </Field>

      <div>
        <div className="mb-1 font-medium" aria-hidden="true">Quantization</div>
        <Segment
          name="quant" legend="Quantization" value={s.quant} onChange={(quant) => onChange({ quant })}
          options={(['fp16', 'fp8', 'fp4'] as Precision[]).map((q) => [q, QUANT_LABEL[q]] as const)}
        />
        <p className="mt-1.5 text-sm text-soft">{HINT[s.quant]}</p>
      </div>

      <Field label="Hardware" htmlFor="gpu">
        <RigPicker rig={s.rigs[0]!} id="gpu" label="Hardware" onChange={(r) => setRig(0, r)} />
      </Field>
      {s.rigs.slice(1).map((rig, i) => (
        <div key={i} className="grid gap-1">
          <div className="flex items-baseline justify-between">
            <span className="font-medium">Compared with</span>
            <button type="button" className="link" onClick={() => { onChange({ rigs: s.rigs.filter((_, j) => j !== i + 1) }); document.getElementById('gpu')?.focus() }}>
              Remove
            </button>
          </div>
          <RigPicker rig={rig} id={`vs-${i + 1}`} label={`Comparison ${i + 1}`} onChange={(r) => setRig(i + 1, r)} />
        </div>
      ))}
      {s.rigs.length < MAX_RIGS && (
        <button
          type="button"
          className="btn justify-self-start"
          onClick={() => {
            const next = ['rubin', 'groq-rack', 'h100'].find((id) => !s.rigs.some((r) => r.hardwareId === id))!
            onChange({ rigs: [...s.rigs, { hardwareId: next, units: 1 }] })
            document.getElementById('gpu')?.focus()
          }}
        >
          Add a chip to compare
        </button>
      )}

      {s.rigs.some(canShare) && (
        <div>
          <div className="mb-1 font-medium" aria-hidden="true">Cards at home</div>
          <Segment
            name="sharing" legend="How cards at home share the model" value={s.sharing} onChange={(sharing) => onChange({ sharing })}
            options={[['turns', 'Take turns'], ['together', 'Work together']]}
          />
          <p className="mt-1.5 text-sm text-soft">{SHARING[s.sharing]}</p>
        </div>
      )}

      <Field label="Users at once" htmlFor="users" value={String(s.users)}>
        <input
          id="users" type="range" min={0} max={stepFromUsers(MAX_USERS)} value={stepFromUsers(s.users)}
          aria-valuetext={`${s.users} users`}
          onChange={(e) => onChange({ users: usersFromStep(Number(e.target.value), s.users) })}
        />
      </Field>
      <Field label="Conversation length" htmlFor="context" value={s.context === 0 ? 'not counted' : `${tokens(s.context)} tokens`}>
        <input
          id="context" type="range" min={0} max={CONTEXT_STEPS.length - 1} value={contextIndex}
          aria-valuetext={`${s.context} tokens`}
          onChange={(e) => onChange({ context: CONTEXT_STEPS[Number(e.target.value)]! })}
        />
      </Field>

      <details className="faq">
        <summary className="flex min-h-11 items-center justify-between font-medium">Fine-tune</summary>
        <div className="mt-3">
          <Field label="Bandwidth really reached" htmlFor="efficiency" value={percent(efficiency)}>
            <input
              id="efficiency" type="range" min={10} max={100} step={5} value={Math.round(efficiency * 100)}
              onChange={(e) => onChange({ efficiency: Number(e.target.value) / 100 })}
            />
          </Field>
          {s.efficiency !== null && (
            <button type="button" className="link" onClick={() => onChange({ efficiency: null })}>
              Back to the measured {percent(BANDWIDTH_EFFICIENCY)}
            </button>
          )}
        </div>
      </details>
    </form>
  )
}
