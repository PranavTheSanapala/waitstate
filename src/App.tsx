import { useCallback, useEffect, useRef, useState } from 'react'
import { Mark } from './brand/Mark'
import { LiveCount, useLiveCount } from './components/LiveCount'
import { HardwarePage } from './pages/HardwarePage'
import { Home } from './pages/Home'
import { Learn } from './pages/Learn'
import { MethodPage } from './pages/MethodPage'
import { Simulator } from './pages/Simulator'
import { OpenScenario, pageFrom, PAGES, type Page } from './router'
import { formatScenario, parseScenario, type Scenario } from './state/scenario'

const NAV: [Page, string][] = [['simulator', 'Simulator'], ['learn', 'How it works'], ['hardware', 'Chips'], ['method', 'The math']]

export function App() {
  const [page, setPage] = useState<Page>(() => pageFrom(location.hash, location.search))
  const [scenario, setScenario] = useState<Scenario>(() => parseScenario(location.search))
  const main = useRef<HTMLElement>(null)
  const settled = useRef(false)
  /** The query we last read or wrote, to tell our own changes from the reader's. */
  const known = useRef(location.search)
  const live = useLiveCount()
  const patch = useCallback((p: Partial<Scenario>) => setScenario((s) => ({ ...s, ...p })), [])
  const query = formatScenario(scenario)

  useEffect(() => {
    const onMove = () => {
      setPage(pageFrom(location.hash, location.search))
      if (location.search !== known.current) {
        known.current = location.search
        setScenario(parseScenario(location.search))
      }
    }
    addEventListener('popstate', onMove)
    addEventListener('hashchange', onMove)
    return () => {
      removeEventListener('popstate', onMove)
      removeEventListener('hashchange', onMove)
    }
  }, [])

  useEffect(() => {
    if (page !== 'simulator') return
    // Browsers limit how often the address may change, so wait for sliders to settle.
    const timer = setTimeout(() => {
      try {
        history.replaceState(null, '', `${query}#simulator`)
        known.current = query
      } catch {
        // Sandboxed frames refuse this; the copy button still works.
      }
    }, 200)
    return () => clearTimeout(timer)
  }, [query, page])

  useEffect(() => {
    document.title = PAGES[page]
    // Leave the first page alone: the browser already put the reader where they were.
    if (settled.current) {
      scrollTo({ top: 0, behavior: 'instant' })
      main.current?.focus({ preventScroll: true })
    }
    settled.current = true
  }, [page])

  const open = useCallback((s: Scenario) => {
    setScenario(s)
    setPage('simulator')
    try {
      const next = formatScenario(s)
      history.pushState(null, '', `${next}#simulator`)
      known.current = next
    } catch {
      location.hash = 'simulator'
    }
  }, [])

  return (
    <OpenScenario value={open}>
      <a href="#main" className="sr-only" onClick={(e) => { e.preventDefault(); main.current?.focus() }}>Skip to content</a>
      <header className="on-brand sticky top-0 z-30 !bg-none bg-brand">
        <div className="wrap flex flex-wrap items-center gap-x-3 gap-y-0 sm:gap-x-8 border-b border-line">
          <a href="#home" className="flex min-h-13 items-center gap-2.5" aria-current={page === 'home' ? 'page' : undefined}>
            <Mark className="size-5" />
            <span className="big text-2xl">Waitstate</span>
          </a>
          <div className="ml-auto text-sm sm:order-last sm:text-base"><LiveCount count={live} /></div>
          <nav aria-label="Pages" className="order-last -mx-2 flex basis-full sm:order-none sm:basis-auto">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined} className="nav-link">{label}</a>
            ))}
          </nav>
        </div>
      </header>

      <main ref={main} tabIndex={-1} className="page outline-none" key={page}>
        {page === 'home' && <Home />}
        {page === 'simulator' && <Simulator scenario={scenario} onChange={patch} />}
        {page === 'learn' && <Learn />}
        {page === 'hardware' && <HardwarePage />}
        {page === 'method' && <MethodPage />}
      </main>

      <footer className="on-panel">
        <div className="wrap flex flex-wrap items-center justify-between gap-x-10 gap-y-4 py-9">
          <p className="max-w-[52ch] text-soft">Waitstate estimates writing speed from published chip figures. Measure before you spend money on it.</p>
          <a className="link" href="https://github.com/PranavTheSanapala/waitstate" target="_blank" rel="noreferrer">Source code on GitHub</a>
        </div>
      </footer>
    </OpenScenario>
  )
}
