// Keep the bottle in the same position so the tube and cap read as the moving parts.
export function BottleTaskIcon({ insert }: { insert: boolean }) {
  return (
    <svg viewBox="0 0 44 48" aria-hidden="true" fill="none" stroke="currentColor"
      strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
      <g className="task-bottle">
        <path d="M16 20h12v6c0 3 5 4 5 9v7a2.5 2.5 0 0 1-2.5 2.5h-17A2.5 2.5 0 0 1 11 42v-7c0-5 5-6 5-9Z"
          fill="currentColor" fillOpacity=".09" />
        <path d="M14.5 20h15M15 24h3.5m7 0H29M11 36h22" />
      </g>
      {insert ? <>
        <path d="M22 30V5" strokeWidth="5.5" />
        <path d="M22 28V5" stroke="var(--task-face)" strokeWidth="1.5" />
        <path d="M33 4v11m-4-4 4 4 4-4" strokeWidth="2.6" />
      </> : <>
        <path d="M14.5 9h15v7h-15z" fill="currentColor" strokeWidth="1.6" />
        <path d="M18 11v3m4-3v3m4-3v3" stroke="var(--task-face)" strokeWidth="1.5" />
        <path d="M35 13C35 3 19 1 9 8m1-5L8 9l6 1" strokeWidth="2.6" />
      </>}
    </svg>
  )
}
