import { expect, it } from 'vitest'
import { pageFrom, sectionFrom } from '../src/router'

it('opens the page named in the address', () => {
  expect(pageFrom('#learn', '')).toBe('learn')
  expect(pageFrom('#learn', '?model=8b')).toBe('learn')
})
it('sends links made before there were pages to the simulator', () => {
  expect(pageFrom('', '?model=70b&gpu=h100')).toBe('simulator')
})
it('falls back to the home page', () => {
  expect(pageFrom('', '')).toBe('home')
  expect(pageFrom('#nope', '')).toBe('home')
  expect(pageFrom('#toString', '')).toBe('home')
})
it('reads a section after the page', () => {
  expect(pageFrom('#method/same-card', '')).toBe('method')
  expect(sectionFrom('#method/same-card')).toBe('same-card')
  expect(sectionFrom('#method')).toBeNull()
  expect(sectionFrom('')).toBeNull()
})
