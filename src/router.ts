import { createContext, useContext } from 'react'
import type { Scenario } from './state/scenario'

/** Pages live in the hash, so any static host can serve them without redirects. */
export const PAGES = {
  home: 'Waitstate: how long is your GPU waiting?',
  simulator: 'Simulator · Waitstate',
  learn: 'How it works · Waitstate',
  hardware: 'Chips compared · Waitstate',
  method: 'The math · Waitstate',
} as const

export type Page = keyof typeof PAGES

/** `#method/same-card` is a section of the method page. */
const split = (hash: string) => hash.replace(/^#/, '').split('/')
export const sectionFrom = (hash: string): string | null => split(hash)[1] || null

/** Links from before there were pages have a query and no hash: they open the simulator. */
export function pageFrom(hash: string, search: string): Page {
  const name = split(hash)[0]!
  if (Object.hasOwn(PAGES, name)) return name as Page
  const query = new URLSearchParams(search)
  return query.has('model') || query.has('gpu') ? 'simulator' : 'home'
}

/** Opens the simulator on a given setup. */
export const OpenScenario = createContext<(s: Scenario) => void>(() => {})
export const useOpenScenario = () => useContext(OpenScenario)
