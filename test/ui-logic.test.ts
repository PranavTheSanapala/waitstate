import { expect, it } from 'vitest'
import { percent, seconds, spec } from '../src/format'
import { evaluate, MAX_USERS, parseScenario } from '../src/state/scenario'
import { stepFromUsers, usersFromStep } from '../src/state/usersSlider'
import { suggest } from '../src/suggestions'

it('the users slider moves on every arrow key press, both ways', () => {
  let users = 1
  while (users < MAX_USERS) {
    const next = usersFromStep(stepFromUsers(users) + 1, users)
    expect(next).toBeGreaterThan(users)
    users = next
  }
  while (users > 1) {
    const next = usersFromStep(stepFromUsers(users) - 1, users)
    expect(next).toBeLessThan(users)
    users = next
  }
})

it('only suggests changes that fit', () => {
  for (const link of ['?model=70b&quant=fp16', '?model=70b&batch=64', '?model=405b&quant=fp16', '?model=8b&gpu=rtx4090', '?model=8b&gpu=m4max&batch=1024']) {
    const s = parseScenario(link)
    for (const g of suggest(s)) expect(evaluate({ ...s, ...g.patch })[0]!.estimate.fits).toBe(true)
  }
})

it('offers a way out when one change is not enough', () => {
  const labels = suggest(parseScenario('?model=700b&quant=fp8&gpu=h100')).map((g) => g.label)
  expect(labels).toEqual(['Use 8 × H100 and INT4'])
})

it('does not offer more users to a chip that is already flat out', () => {
  expect(suggest(parseScenario('?model=8b&quant=int4&gpu=m4max&batch=64&ctx=512'))).toEqual([])
})

it('formats without inventing precision or hiding small shares', () => {
  expect(spec(3.35e12)).toBe('3.35 TB')
  expect(percent(0.9971)).toBe('99.7%')
  expect(percent(0.00001)).toBe('<0.01%')
  expect(percent(0.08)).toBe('8%')
  expect(seconds(0.0000092)).toBe('9.2 µs')
})
