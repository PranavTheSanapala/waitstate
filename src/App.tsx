import { useCallback, useEffect, useRef, useState } from 'react'
import { useLiveCount } from './components/LiveCount'
import { Footer, Nav } from './components/Shell'
import { HardwarePage } from './pages/HardwarePage'
import { Home } from './pages/Home'
import { Learn } from './pages/Learn'
import { MethodPage } from './pages/MethodPage'
import { Simulator } from './pages/Simulator'
import { OpenScenario, pageFrom, PAGES, sectionFrom, type Page } from './router'
import { DEFAULT_SCENARIO, formatScenario, parseScenario, type Scenario } from './state/scenario'

const DEFAULT_QUERY = formatScenario(DEFAULT_SCENARIO)

export function App() {
  const [page, setPage] = useState<Page>(() => pageFrom(location.hash, location.search))
  const [section, setSection] = useState(() => sectionFrom(location.hash))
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
      setSection(sectionFrom(location.hash))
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
    if (page !== 'simulator' && page !== 'home') return
    // An untouched home page keeps its clean address.
    if (page === 'home' && !location.search && query === DEFAULT_QUERY) return
    // Browsers limit how often the address may change, so wait for sliders to settle.
    const timer = setTimeout(() => {
      try {
        history.replaceState(null, '', `${query}#${page}`)
        known.current = query
      } catch {
        // Sandboxed frames refuse this; the copy button still works.
      }
    }, 200)
    return () => clearTimeout(timer)
  }, [query, page])

  useEffect(() => {
    document.title = PAGES[page]
    const target = section && document.getElementById(section)
    if (target) {
      settled.current = true
      const show = () => target.scrollIntoView({ behavior: 'instant' })
      show()
      target.focus({ preventScroll: true })
      // On a first visit the fonts arrive after this and move the text.
      let stale = document.fonts.status === 'loaded'
      if (!stale) void document.fonts.ready.then(() => { if (!stale) show() })
      return () => { stale = true }
    }
    // Leave the first page alone: the browser already put the reader where they were.
    if (settled.current) {
      scrollTo({ top: 0, behavior: 'instant' })
      main.current?.focus({ preventScroll: true })
    }
    settled.current = true
  }, [page, section])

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
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:bg-white focus:px-4 focus:py-3" onClick={(e) => { e.preventDefault(); main.current?.focus() }}>Skip to content</a>
      <Nav page={page} live={live} />
      <main ref={main} tabIndex={-1} className="enter outline-none" key={page}>
        {page === 'home' && <Home scenario={scenario} onChange={patch} />}
        {page === 'simulator' && <Simulator scenario={scenario} onChange={patch} />}
        {page === 'learn' && <Learn />}
        {page === 'hardware' && <HardwarePage />}
        {page === 'method' && <MethodPage />}
      </main>

      <div className="foot max-md:hidden" />
      <Footer />
    </OpenScenario>
  )
}
