import { useEffect, useState, type ReactNode } from 'react'

export interface Chapter { id: string; title: string; body: ReactNode; figure?: ReactNode; note?: string }

/** A long read with its contents beside it. The section on screen is marked. */
export function Article({ title, intro, chapters, end }: { title: string; intro: string; chapters: Chapter[]; end?: ReactNode }) {
  const [here, setHere] = useState(chapters[0]!.id)
  useEffect(() => {
    const onScroll = () => {
      const passed = chapters.filter((c) => (document.getElementById(c.id)?.getBoundingClientRect().top ?? 1e9) < innerHeight * 0.4)
      setHere((passed.at(-1) ?? chapters[0]!).id)
    }
    addEventListener('scroll', onScroll, { passive: true })
    return () => removeEventListener('scroll', onScroll)
  }, [chapters])
  const go = (id: string) => {
    const el = document.getElementById(id)
    el?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
    el?.focus({ preventScroll: true })
  }
  return (
    <div className="wrap grid gap-x-16 pt-10 pb-24 sm:pt-16 lg:grid-cols-[230px_minmax(0,1fr)]">
      <nav aria-label="On this page" className="max-lg:hidden">
        <ul className="sticky top-28 grid gap-1 border-l border-line">
          {chapters.map((c) => (
            <li key={c.id}>
              <button type="button" aria-current={here === c.id ? 'location' : undefined} onClick={() => go(c.id)}
                className="-ml-px block min-h-8 border-l border-transparent py-1 pl-4 text-left text-[15px] leading-snug text-soft transition-colors hover:text-ink aria-[current]:border-ink aria-[current]:text-ink">{c.title}</button>
            </li>
          ))}
        </ul>
      </nav>
      <article className="min-w-0">
        <h1 className="text-[clamp(38px,5vw,64px)]!">{title}</h1>
        <p className="mt-5 max-w-[60ch] text-xl leading-normal text-soft">{intro}</p>
        {chapters.map((c) => (
          <section key={c.id} id={c.id} tabIndex={-1} className="mt-14 border-t border-line pt-10 outline-none">
            <h2 className="text-[clamp(26px,2.6vw,34px)]! leading-tight!">{c.title}</h2>
            <div className="mt-4 grid max-w-[66ch] gap-3.5 text-[17px]">{c.body}</div>
            {c.figure && <div className="mt-7 rounded-[10px] border border-line bg-[#faf9f7] p-[clamp(16px,2.6vw,32px)]">{c.figure}</div>}
            {c.note && <p className="mt-3 text-sm text-soft">{c.note}</p>}
          </section>
        ))}
        {end}
      </article>
    </div>
  )
}
