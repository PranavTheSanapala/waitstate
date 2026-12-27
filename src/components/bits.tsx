import type { CSSProperties, ReactNode } from 'react'
import { formatScenario, type Scenario } from '../state/scenario'
import { useOpenScenario } from '../router'
import { useTween } from '../motion'

/** A number that glides to its new value. Screen readers only get the final one. */
export function Tween({ value, from, ms, format }: { value: number; from?: number; ms?: number; format: (n: number) => string }) {
  const shown = useTween(value, from, ms)
  return (
    <>
      <span aria-hidden="true">{format(shown)}</span>
      <span className="sr-only">{format(value)}</span>
    </>
  )
}

/** A link that opens the simulator on a setup. It is a real address, so a new tab works too. */
export function ScenarioLink({ scenario, className, style, label, children }: { scenario: Scenario; className?: string; style?: CSSProperties; label?: string; children: ReactNode }) {
  const open = useOpenScenario()
  return (
    <a
      href={`${formatScenario(scenario)}#simulator`}
      className={className}
      style={style}
      aria-label={label}
      onClick={(e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return
        e.preventDefault()
        open(scenario)
      }}
    >
      {children}
    </a>
  )
}

export function Out({ href, children }: { href: string; children: ReactNode }) {
  return <a className="link" href={href} target="_blank" rel="noreferrer">{children}</a>
}

export function Segment<T extends string>({ name, legend, options, value, onChange }: {
  name: string
  legend: string
  options: readonly (readonly [T, string])[]
  value: T
  onChange: (v: T) => void
}) {
  return (
    <fieldset className={`segment ${options.length > 3 ? 'max-sm:grid-flow-row max-sm:grid-cols-2' : ''}`}>
      <legend className="sr-only">{legend}</legend>
      {options.map(([id, label]) => (
        <label key={id}>
          <input className="sr-only" type="radio" name={name} checked={value === id} onChange={() => onChange(id)} />
          {label}
        </label>
      ))}
    </fieldset>
  )
}
