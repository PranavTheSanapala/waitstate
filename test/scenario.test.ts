import { expect, it } from 'vitest'
import { DEFAULT_SCENARIO, evaluate, formatScenario, parseScenario, type Scenario } from '../src/state/scenario'

it('reads the link format from the product spec', () => {
  expect(parseScenario('?model=70b&quant=fp8&gpu=h100&batch=1')).toEqual({ ...DEFAULT_SCENARIO, modelId: '70b' })
})

it('round-trips every setting', () => {
  const s: Scenario = {
    modelId: '13b-custom', quant: 'fp4', users: 48, context: 8192, efficiency: 0.65, sharing: 'together',
    rigs: [{ hardwareId: 'rtx5090', units: 2 }, { hardwareId: 'mi355x', units: 1 }, { hardwareId: 'groq-rack', units: 1 }],
  }
  expect(formatScenario(s)).toContain('gpu=2x-rtx5090')
  expect(formatScenario(s)).toContain('vs=mi355x,groq-rack')
  expect(parseScenario(formatScenario(s))).toEqual(s)
})

it('lets cards at home take turns unless the link says otherwise', () => {
  const speed = (link: string) => evaluate(parseScenario(link))[0]!.estimate.tokensPerSecondPerUser
  const two = '?model=32b&quant=int4&gpu=2x-rtx4090'
  expect(speed(two)).toBe(speed('?model=32b&quant=int4&gpu=rtx4090'))
  expect(speed(`${two}&split=together`)).toBeGreaterThan(speed(two) * 1.3)
  // A setup the choice does not touch keeps its short link.
  expect(formatScenario({ ...DEFAULT_SCENARIO, sharing: 'together' })).toBe(formatScenario(DEFAULT_SCENARIO))
})

it('survives a broken link', () => {
  expect(parseScenario('?model=zzz&quant=fp2&gpu=tpu&batch=lots&ctx=&eff=9&vs=,,x')).toEqual(DEFAULT_SCENARIO)
  expect(parseScenario('?batch=-5&gpu=900x-h100')).toMatchObject({ users: 1, rigs: [{ units: 8 }] })
})

it('evaluates one result per rig', () => {
  const results = evaluate(parseScenario('?gpu=2x-h100&vs=rubin'))
  expect(results.map((r) => r.label)).toEqual(['2 × H100', 'Rubin'])
})
