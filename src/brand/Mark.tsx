/** Five slats: the first one works while the other four wait. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 48 48" className={className} aria-hidden="true">
      <path fill="currentColor" d="M0 0h8v48H0zM10 24h8v24h-8zM20 24h8v24h-8zM30 24h8v24h-8zM40 24h8v24h-8z" />
    </svg>
  )
}
