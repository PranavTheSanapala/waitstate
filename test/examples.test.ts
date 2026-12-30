import { readFileSync, readdirSync } from 'node:fs'
import { expect, it } from 'vitest'
import { evaluate, parseScenario } from '../src/state/scenario'

/** Every fixed setup written into a page. One asks whether a model fits, and is meant not to. */
const MEANT_NOT_TO_FIT = '?model=70b&quant=int4&gpu=rtx4090&batch=1&ctx=4096'
const setups = ['pages', 'components'].flatMap((dir) =>
  readdirSync(`src/${dir}`).flatMap((file) => readFileSync(`src/${dir}/${file}`, 'utf8').match(/\?model=[^'"`$]+(?=['"`])/g) ?? []))

it('finds the setups', () => expect(setups.length).toBeGreaterThan(10))

it.each(setups.filter((s) => s !== MEANT_NOT_TO_FIT))('%s fits, so the page has a speed to show', (link) => {
  for (const r of evaluate(parseScenario(link))) expect(r.estimate.fits, r.label).toBe(true)
})

it('the race on the home page starts with three chips that hold both of its models', () => {
  const chips = /useState\(\[('.+?')\]\)/.exec(readFileSync('src/components/TokenRace.tsx', 'utf8'))![1]!.replace(/[' ]/g, '').split(',')
  expect(chips).toHaveLength(3)
  for (const model of ['8b', '70b'])
    for (const r of evaluate(parseScenario(`?model=${model}&quant=fp8&gpu=${chips[0]}&vs=${chips.slice(1).join(',')}&batch=1&ctx=4096`))) expect(r.estimate.fits, r.label).toBe(true)
})
