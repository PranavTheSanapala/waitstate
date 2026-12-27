/** Isometric line drawing. x runs down-right, y down-left, z up. */
type P = [number, number, number]
const at = ([x, y, z]: P) => `${((x - y) * 0.866).toFixed(1)} ${((x + y) * 0.5 - z).toFixed(1)}`
export const poly = (...points: P[]) => `M${points.map(at).join('L')}Z`
export const line = (...points: P[]) => `M${points.map(at).join('L')}`

interface BoxProps { x?: number; y?: number; z?: number; w: number; d: number; h: number; top?: string; side?: string; stroke?: string }

export function Box({ x = 0, y = 0, z = 0, w, d, h, top = '#fff', side = '#efede8', stroke = 'var(--ink)' }: BoxProps) {
  return (
    <g stroke={stroke} strokeWidth="1.1" strokeLinejoin="round">
      <path fill={side} d={poly([x, y + d, z], [x + w, y + d, z], [x + w, y + d, z + h], [x, y + d, z + h])} />
      <path fill={side} d={poly([x + w, y, z], [x + w, y + d, z], [x + w, y + d, z + h], [x + w, y, z + h])} />
      <path fill={top} d={poly([x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h])} />
    </g>
  )
}

/** A stack of thin dies, the way fast memory is built. */
export function Stack({ x = 0, y = 0, z = 0, w = 26, d = 26, layers = 6, gap = 5, top }: { x?: number; y?: number; z?: number; w?: number; d?: number; layers?: number; gap?: number; top?: string }) {
  return <>{Array.from({ length: layers }, (_, i) => <Box key={i} x={x} y={y} z={z + i * gap} w={w} d={d} h={gap - 1} top={i === layers - 1 ? top : undefined} />)}</>
}

const ICON = { className: 'h-24 w-32', preserveAspectRatio: 'xMinYMax meet', 'aria-hidden': true } as const
export const CardIcon = () => (
  <svg viewBox="-54 -41 108 74" {...ICON}>
    <Box x={-26} y={-34} w={52} d={68} h={9} />
    <Box x={-12} y={-24} z={9} w={24} d={24} h={3} top="var(--work)" />
    <path d={line([-18, 8, 9], [18, 8, 9]) + line([-18, 14, 9], [18, 14, 9]) + line([-18, 20, 9], [18, 20, 9])} stroke="var(--ink)" fill="none" />
  </svg>
)
export const BitsIcon = () => (
  <svg viewBox="-54 -64 108 92" {...ICON}>
    {[[-34, 40], [-8, 22], [18, 11]].map(([x, h], i) => <Box key={i} x={x} y={-10} w={20} d={20} h={h!} top={i === 2 ? 'var(--work)' : undefined} />)}
  </svg>
)
export const PeopleIcon = () => (
  <svg viewBox="-54 -43 108 74" {...ICON}>
    {[0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => <Box key={`${r}${c}`} x={-32 + c * 22} y={-32 + r * 22} w={16} d={16} h={r + c === 2 && r === 1 ? 20 : 9} top={r === 1 && c === 1 ? 'var(--work)' : undefined} />))}
  </svg>
)
export const StackIcon = () => (
  <svg viewBox="-54 -60 108 90" {...ICON}>
    <Stack x={-34} y={-14} layers={7} /><Box x={6} y={-14} w={30} d={30} h={5} top="var(--work)" />
  </svg>
)
