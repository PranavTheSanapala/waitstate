import { useEffect, useMemo, useRef, useState } from 'react'
import { Mark } from '../brand/Mark'
import { HARDWARE } from '../engine/hardware'
import { num } from '../format'
import type { Page } from '../router'
import { evaluate, parseScenario } from '../state/scenario'
import { ScenarioLink } from './bits'
import { LiveCount } from './LiveCount'

const REPO = 'https://github.com/PranavTheSanapala/waitstate'
const SISTER = 'https://github.com/PranavTheSanapala/softmaxx'
const NAV: [Page, string][] = [['simulator', 'Simulator'], ['learn', 'How it works'], ['hardware', 'Chips'], ['method', 'The math']]

const SURFACES: Record<string, string> = { black: 'on-black', plaster: 'bg-plaster', stone: 'bg-stone', mist: 'bg-mist', paper: 'bg-white' }

/** The surface passing under the bar. The bar is black at the very top of every page. */
function useSurface(page: Page): string {
  const [surface, setSurface] = useState('black')
  useEffect(() => {
    const read = () => {
      if (scrollY < 8) return setSurface('black')
      const under = [...document.querySelectorAll<HTMLElement>('[data-surface]')].find((el) => {
        const box = el.getBoundingClientRect()
        return box.top <= 40 && box.bottom > 40
      })
      setSurface(under?.dataset.surface ?? 'paper')
    }
    read()
    addEventListener('scroll', read, { passive: true })
    addEventListener('resize', read)
    return () => {
      removeEventListener('scroll', read)
      removeEventListener('resize', read)
    }
  }, [page])
  return surface
}

export function Nav({ page, live }: { page: Page; live: number | null }) {
  const [open, setOpen] = useState(false)
  const menu = useRef<HTMLButtonElement>(null)
  const surface = useSurface(page)
  useEffect(() => setOpen(false), [page])
  useEffect(() => {
    if (!open) return
    const close = (e: KeyboardEvent) => { if (e.key !== 'Escape') return; setOpen(false); menu.current?.focus() }
    addEventListener('keydown', close)
    return () => removeEventListener('keydown', close)
  }, [open])
  const links = NAV.map(([id, label]) => (
    <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined} onClick={() => setOpen(false)}
      className="flex min-h-11 items-center text-soft transition-colors hover:text-ink aria-[current]:text-ink">{label}</a>
  ))
  return (
    <header className={`sticky top-0 z-40 border-b transition-colors duration-300 ${SURFACES[surface]} ${surface === 'black' ? 'border-transparent' : 'border-line'}`}>
      <div className="wrap flex h-16 items-center gap-6">
        <a href="#home" className="flex min-h-11 items-center gap-2.5 text-[21px] font-medium tracking-[-.03em]" aria-current={page === 'home' ? 'page' : undefined}>
          <Mark className="size-[18px]" />Waitstate
        </a>
        <nav aria-label="Pages" className="mx-auto hidden gap-8 md:flex">{links}</nav>
        <div className="ml-auto flex items-center gap-5 md:ml-0">
          <span className="text-sm text-soft"><LiveCount count={live} /></span>
          <a href={REPO} target="_blank" rel="noreferrer" className="btn !min-h-10 !bg-transparent max-md:hidden">GitHub</a>
          <button ref={menu} type="button" className="btn !min-h-10 !bg-transparent md:hidden" aria-expanded={open} aria-controls="menu" onClick={() => setOpen((o) => !o)}>{open ? 'Close' : 'Menu'}</button>
        </div>
      </div>
      {open && (
        <nav id="menu" aria-label="Pages" className="wrap enter absolute inset-x-0 top-full grid border-y border-line bg-inherit pb-5 text-xl md:hidden">
          {links}
          <a href={REPO} target="_blank" rel="noreferrer" className="flex min-h-11 items-center text-soft">GitHub</a>
        </nav>
      )}
    </header>
  )
}

/** Speeds of every chip for one fixed job, all worked out by the engine. */
export function Ticker() {
  const quotes = useMemo(() => HARDWARE.map((h) => {
    const scenario = parseScenario(`?model=8b&quant=fp8&gpu=${h.id}&batch=1&ctx=4096`)
    return { name: h.shortName, scenario, rate: evaluate(scenario)[0]!.estimate.tokensPerSecondPerUser }
  }), [])
  return (
    <div data-surface="black" className="on-black border-t border-line">
      <div className="wrap flex h-11 items-center gap-6">
        <span className="mono flex-none text-soft max-md:hidden">Llama 8B, one user, est. tok/s</span>
        <div onBlur={(e) => { e.currentTarget.scrollLeft = 0 }} className="ticker-box min-w-0 flex-1 overflow-hidden [mask-image:linear-gradient(90deg,transparent,#000_4%,#000_96%,transparent)]">
          <div className="ticker flex w-max">
            {/* Four copies fill the widest screens and loop without a seam. Only the first is read out. */}
            {[0, 1, 2, 3].map((copy) => (
              <div key={copy} className="flex" aria-hidden={copy > 0} inert={copy > 0}>
                {quotes.map((q, i) => (
                  <ScenarioLink key={i} scenario={q.scenario} className="mono flex min-h-11 items-center gap-2 pr-9 whitespace-nowrap -outline-offset-4! hover:underline">
                    <span className="text-soft">{q.name}</span>{num(q.rate)}
                  </ScenarioLink>
                ))}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

const COLUMNS: { title: string; links: [string, string][] }[] = [
  { title: 'Product', links: [['Simulator', '#simulator'], ['Chips', '#hardware']] },
  { title: 'Learn', links: [['How it works', '#learn'], ['The math', '#method']] },
  { title: 'Open source', links: [['Source code', REPO], ['Report an error', `${REPO}/issues/new`], ['MIT license', `${REPO}/blob/main/LICENSE`]] },
  { title: 'Sister project', links: [['Softmaxx', SISTER]] },
]

export function Footer() {
  return (
    <footer data-surface="black" className="on-black relative z-30 overflow-hidden">
      <div className="wrap pt-20">
        <div className="grid gap-x-10 gap-y-12 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,2fr)]">
          <p className="max-w-[26ch] text-[21px] leading-snug tracking-[-.014em]">Estimates of how fast language models run, and what holds them back.</p>
          <div className="grid grid-cols-2 gap-x-6 gap-y-10 sm:grid-cols-4">
            {COLUMNS.map((c) => (
              <div key={c.title}>
                <h2 className="mb-2 text-base! leading-normal! tracking-normal! text-soft">{c.title}</h2>
                {c.links.map(([label, href]) => (
                  <a key={href} href={href} className="flex min-h-9 items-center hover:underline" {...(href.startsWith('http') ? { target: '_blank', rel: 'noreferrer' } : {})}>{label}</a>
                ))}
              </div>
            ))}
          </div>
        </div>
        <p className="mt-16 border-t border-line pt-5 text-sm text-soft">Speeds are estimates from published figures. Measure before you spend money on them.</p>
      </div>
      {/* The name, built from the same slats as the time strip. */}
      <svg viewBox="0 0 1200 210" className="mt-10 block w-full" aria-hidden="true">
        <defs>
          <pattern id="slat" width="9" height="8" patternUnits="userSpaceOnUse"><rect width="3.4" height="8" fill="#5a5750" /></pattern>
          <clipPath id="name"><text x="600" y="205" textAnchor="middle" fontSize="272" fontWeight="500" letterSpacing="-14">Waitstate</text></clipPath>
        </defs>
        <g clipPath="url(#name)">
          <rect width="1200" height="260" fill="url(#slat)" />
          <rect className="footer-light" y="0" width="150" height="260" fill="url(#slat)" style={{ filter: 'brightness(2.4)' }} />
        </g>
      </svg>
    </footer>
  )
}
