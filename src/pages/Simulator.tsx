import { ScenarioLink } from '../components/bits'
import { Light } from '../components/Light'
import { Workbench } from '../components/Workbench'
import { parseScenario, type Scenario } from '../state/scenario'

const PRESETS: [string, string][] = [
  ['70B on H100, Rubin and Groq', '?model=70b&quant=fp8&gpu=2x-h100&vs=rubin,groq-rack&batch=16&ctx=4096'],
  ['A gaming PC running 8B', '?model=8b&quant=int4&gpu=rtx5090&vs=rtx4090,m4max&batch=1&ctx=8192'],
  ['A busy chat app on one H200', '?model=14b&quant=fp8&gpu=h200&batch=64&ctx=2048'],
  ['405B on eight B200s', '?model=405b&quant=fp8&gpu=8x-b200&vs=8x-mi355x&batch=32&ctx=8192'],
]

export function Simulator({ scenario, onChange }: { scenario: Scenario; onChange: (patch: Partial<Scenario>) => void }) {
  return (
    <div data-surface="plaster" className="relative bg-plaster">
      <Light />
      <div className="wrap relative pt-8 pb-20 sm:pt-10">
        <h1 className="text-[clamp(32px,3.6vw,46px)]! leading-tight!">Simulator</h1>
        <p className="mt-2 max-w-[60ch] text-soft">Change anything and the numbers follow. The address keeps your setup, so you can share it.</p>
        <ul aria-label="Examples" className="mt-5 mb-6 flex flex-wrap gap-2">
          {PRESETS.map(([label, query]) => (
            <li key={label}><ScenarioLink scenario={parseScenario(query)} className="btn !min-h-10 !px-3 text-sm">{label}</ScenarioLink></li>
          ))}
        </ul>
        <Workbench scenario={scenario} onChange={onChange} />
      </div>
    </div>
  )
}
