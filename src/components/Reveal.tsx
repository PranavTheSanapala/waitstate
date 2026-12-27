import { useEffect, useRef, useState, type CSSProperties } from 'react'

/** A heading whose words are lit from first to last when it scrolls in. */
export function Reveal({ text, as: Tag = 'h2', className = '' }: { text: string; as?: 'h1' | 'h2' | 'h3'; className?: string }) {
  const ref = useRef<HTMLHeadingElement>(null)
  const [on, setOn] = useState(false)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry!.isIntersecting) return
      setOn(true)
      observer.disconnect()
    }, { rootMargin: '0px 0px -8% 0px' })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])
  const words = text.split(' ')
  return (
    <Tag ref={ref} className={`reveal ${on ? 'on' : ''} ${className}`}>
      {words.map((w, i) => <span key={i} style={{ '--i': i } as CSSProperties}>{w}{i < words.length - 1 && ' '}</span>)}
    </Tag>
  )
}
