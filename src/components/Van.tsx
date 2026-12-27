/** The delivery van, 78 x 61 units with its wheels. */
export function Van({ y = 0 }: { y?: number }) {
  return (
    <g transform={`translate(0 ${y})`}>
      <rect width="58" height="50" rx="5" fill="#8ea0ff" />
      <path d="M60 14h16l14 17v19H60z" fill="#fff" strokeLinejoin="round" />
      <path d="M65 19h9l9 11H65z" fill="var(--panel)" />
      <text x="29" y="30" fontSize="13" fontWeight="600" textAnchor="middle" fill="var(--panel)">weights</text>
      {[18, 72].map((x) => (
        <g key={x}>
          <circle cx={x} cy="51" r="10" fill="var(--panel)" stroke="#fff" strokeWidth="3" />
          <circle cx={x} cy="51" r="3" fill="#fff" />
        </g>
      ))}
    </g>
  )
}
