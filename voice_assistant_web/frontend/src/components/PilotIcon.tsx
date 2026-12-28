const paths = {
  guide: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9a3 3 0 1 1 4 2.8Q12 12.2 12 14m0 2.5v.2',
  hand: 'M7 12V6a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-6a1.5 1.5 0 0 1 3 0v7-4a1.5 1.5 0 0 1 3 0v7a7 7 0 0 1-12.4 4.5l-4-5.8q-.8-2.2 1.6-2.1L7 14z',
  pair: 'M2 20h7m6 0h7M5 20v-5l-2-5 5-5 2 2-5 5m3-7V3h3m8 17v-5l2-5-5-5-2 2 5 5m-3-7V3h-3',
  moon: 'M20.8 14.2A9 9 0 0 1 9.8 3.3a9.1 9.1 0 1 0 11 10.9Z',
  micOff: 'M3 3l18 18M9 5a3 3 0 0 1 6 0v5m-6-1v1a3 3 0 0 0 4.5 2.6M5 10a7 7 0 0 0 11.5 5.4M19 10a7 7 0 0 1-.4 2.4M12 17v4M8 21h8',
  sidebar: 'M3 4h18v16H3zM9 4v16',
  globe: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M3 12h18M12 3q-8 9 0 18 8-9 0-18',
  camera: 'M3 6h12v12H3zM15 10l6-4v12l-6-4',
  expand: 'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',
  close: 'M6 6l12 12M6 18 18 6',
  cube: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',
  text: 'M4 6h16M4 12h16M4 18h10',
  value: 'M3 4v16h18M7 16v-4m5 4V6m5 10V9',
  inference: 'M3 12h4l3-7 4 14 3-7h4',
  record: 'M8 4H5a1 1 0 0 0-1 1v3m12-4h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
  tools: 'M5 6h14M5 12h14M5 18h14M9 4v4m6 2v4m-6 2v4',
  chevron: 'm6 9 6 6 6-6',
  motors: 'M9 6h6v5H9zm-3 3h3m6 0h3m-6 2v5m-5 2h10m-8 0v-2h6v2',
  actions: 'M4 17 10 7l4 7 6-5M4 21h16',
  warning: 'M12 8v4m0 4h.01M10.3 4.7 3.6 17a1.4 1.4 0 0 0 1.2 2h14.4a1.4 1.4 0 0 0 1.2-2L13.7 4.7a1.9 1.9 0 0 0-3.4 0Z',
  parameters: 'M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6',
  insert: 'M12 3v13m-4-4 4 4 4-4M5 17v4h14v-4',
  cap: 'M6 10a6 6 0 0 1 10-3l2 2m0-4v4h-4M18 14a6 6 0 0 1-10 3l-2-2m0 4v-4h4',
  rinse: 'M12 3c2.4 3.4 5.7 6.8 5.7 10a5.7 5.7 0 1 1-11.4 0C6.3 9.8 9.6 6.4 12 3Zm-2 12a2 2 0 0 0 2 2',
  manual: 'M12 3v4m0 10v4M3 12h4m10 0h4m-5 0a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
  home: 'm3 11 9-7 9 7M6 10v10h12V10m-8 10v-5h4v5',
  power: 'M12 3v9m4.7-6.3a7 7 0 1 1-9.4 0',
  demo: 'M6 4h10v16H6zm3 4 4 3-4 3zM3 7v10m16-10v10',
  mic: 'M9 5a3 3 0 1 1 6 0v6a3 3 0 0 1-6 0zm-3 6a6 6 0 0 0 12 0m-6 6v4m-3 0h6',
  exposure: 'M12 3v2m0 14v2M3 12h2m14 0h2M5.6 5.6 7 7m10 10 1.4 1.4M5.6 18.4 7 17m10-10 1.4-1.4M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
  focus: 'M4 5h16v14H4zm4 4h8v6H8z',
  quad: 'M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z',
  previous: 'm15 6-6 6 6 6',
  next: 'm9 6 6 6-6 6',
  play: 'm8 5 12 7-12 7z',
  pause: 'M9 5v14m6-14v14',
  zoom: 'M5 10a5 5 0 1 0 10 0 5 5 0 1 0-10 0m9 4 5 5M8 10h4m-2-2v4',
  refresh: 'M19 6v5h-5m5 0a7 7 0 1 0-.8 5',
  stop: 'M7 7h10v10H7z',
}

export type PilotIconName = keyof typeof paths

export function PilotIcon({ name }: { name: PilotIconName }) {
  return <svg className="pilot-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"
    fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>
}
