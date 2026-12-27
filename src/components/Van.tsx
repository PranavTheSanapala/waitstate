/** The delivery van, 90 x 61 units with its wheels. */
export function Van({ y = 0 }: { y?: number }) {
  return (
    <g transform={`translate(0 ${y})`} stroke="var(--ink)" strokeWidth="1.5" strokeLinejoin="round">
      <rect width="60" height="50" rx="2" fill="#fff" />
      <path d="M60 14h16l14 17v19H60z" fill="#fff" />
      <path d="M65 19h9l9 11H65z" fill="#e4e1da" />
      <text x="30" y="29" fontSize="11.5" textAnchor="middle" fill="var(--ink)" stroke="none" fontFamily="var(--font-mono)">weights</text>
      {[18, 72].map((x) => (
        <g key={x}>
          <circle cx={x} cy="51" r="9" fill="#2b2923" />
          <circle cx={x} cy="51" r="3" fill="#fff" stroke="none" />
        </g>
      ))}
    </g>
  )
}
