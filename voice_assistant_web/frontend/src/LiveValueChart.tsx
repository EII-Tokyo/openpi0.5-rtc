import { useMemo, useState, type PointerEvent } from 'react'

export type ValuePoint = {
  id: number
  value: number
  observed_unix: number
  model_ms: number
  e2e_ms: number
}

export const WINDOW_SECONDS = 180

const plot = { left: 82, right: 557, top: 16, bottom: 235 }
const width = 630
const height = 284

function valueTicks(points: ValuePoint[]) {
  if (!points.length) return [-0.5, -0.4, -0.3, -0.2, -0.1, 0]
  let low = Infinity
  let high = -Infinity
  for (const { value } of points) {
    low = Math.min(low, value)
    high = Math.max(high, value)
  }
  const targetStep = Math.max((high - low) * 1.2, 0.1) / 5
  const magnitude = 10 ** Math.floor(Math.log10(targetStep))
  const step = ([1, 2, 2.5, 5, 10].find(n => n * magnitude >= targetStep) ?? 10) * magnitude
  const padding = Math.max((high - low) * 0.1, step)
  const first = Math.max(Math.round(-4 / step), Math.floor((low - padding) / step))
  const last = Math.min(0, Math.ceil((high + padding) / step))
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toFixed(7)))
}

export function LiveValueChart({
  points, end, origin, live, label, timeLabel, emptyLabel, valueLabel = 'Value', replay,
}: {
  points: ValuePoint[]
  end: number
  origin: number | null
  live: boolean
  label: string
  timeLabel: string
  valueLabel?: string
  emptyLabel: string
  replay?: { playheadId: number; onSeek: (id: number) => void }
}) {
  const [cursor, setCursor] = useState<number | null>(null)
  const elapsed = origin === null ? 0 : Math.max(0, end - origin)
  const left = replay ? 0 : Math.max(0, elapsed - WINDOW_SECONDS)
  const right = replay ? Math.max(1, elapsed) : Math.max(30, elapsed + 1)
  const duration = right - left
  const spacing = replay
    ? duration < 30 ? Math.max(1, Math.ceil(duration / 6)) : Math.ceil(duration / 30) * 5
    : duration > 120 ? 30 : duration > 60 ? 20 : duration > 35 ? 10 : 5
  const x = (seconds: number) => plot.left + (seconds - left) / (right - left) * (plot.right - plot.left)
  const seconds = (point: ValuePoint) => point.observed_unix - (origin ?? point.observed_unix)
  const ticks = useMemo(() => valueTicks(points), [points])
  const lower = ticks[0]
  const upper = ticks[ticks.length - 1]
  const y = (value: number) => plot.bottom - (value - lower) / (upper - lower) * (plot.bottom - plot.top)
  const first = Math.ceil(left / spacing) * spacing
  const times = Array.from({ length: Math.floor((right - first) / spacing) + 1 }, (_, i) => first + i * spacing)
  const path = useMemo(() => points.map((point, i) => {
    const joined = i > 0 && point.observed_unix - points[i - 1].observed_unix < 2.5
    const px = plot.left + (point.observed_unix - (origin ?? point.observed_unix) - left) / duration * (plot.right - plot.left)
    const py = plot.bottom - (point.value - lower) / (upper - lower) * (plot.bottom - plot.top)
    return `${joined ? 'L' : 'M'}${px.toFixed(2)},${py.toFixed(2)}`
  }).join(' '), [points, origin, left, duration, lower, upper])
  const playhead = replay && points.find(point => point.id === replay.playheadId)
  const pointerX = (event: PointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = (event.clientX - rect.left) * width / rect.width
    return x >= plot.left && x <= plot.right ? x : null
  }
  function pointAt(position: number | null) {
    if (position === null) return undefined
    const target = left + (position - plot.left) / (plot.right - plot.left) * duration
    return points.reduce<ValuePoint | undefined>((nearest, point) =>
      !nearest || Math.abs(seconds(point) - target) < Math.abs(seconds(nearest) - target) ? point : nearest, undefined)
  }
  const selected = pointAt(cursor)
  const point = replay ? playhead : selected ?? points[points.length - 1]
  const yDigits = (ticks[1] - ticks[0]) < 0.05 ? 3 : 2

  return <figure className="value-monitor-figure">
    <svg className="value-monitor-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}
      onPointerMove={event => setCursor(pointerX(event))}
      onPointerUp={replay ? event => {
        if (event.button !== 0) return
        const target = pointAt(pointerX(event))
        if (target) replay.onSeek(target.id)
      } : undefined}
      onPointerLeave={() => setCursor(null)}
      onPointerCancel={() => setCursor(null)}>
      {ticks.map(value => <g key={value} className="value-chart-grid">
        <line x1={plot.left} x2={plot.right} y1={y(value)} y2={y(value)} />
        <text x={plot.left - 9} y={y(value) + 4} textAnchor="end">{value.toFixed(yDigits)}</text>
      </g>)}
      {times.map(time => <g key={time} className="value-chart-grid">
        <line x1={x(time)} x2={x(time)} y1={plot.top} y2={plot.bottom} />
        <text x={x(time)} y={plot.bottom + 19} textAnchor="middle">{time}</text>
      </g>)}
      <text className="im-chart-y" x="14" y={height / 2 - 18} textAnchor="middle" transform={`rotate(-90 14 ${height / 2 - 18})`}>{valueLabel}</text>
      <text x={(plot.left + plot.right) / 2} y={height - 8} textAnchor="middle">{timeLabel}</text>
      {points.length === 0 && <text className="value-chart-empty" x={(plot.left + plot.right) / 2}
        y={(plot.top + plot.bottom) / 2} textAnchor="middle">{emptyLabel}</text>}
      <path className="value-chart-series" d={path} fill="none" vectorEffect="non-scaling-stroke" />
      {points.map((sample, i) => {
        const isolated = (i === 0 || sample.observed_unix - points[i - 1].observed_unix >= 2.5)
          && (i === points.length - 1 || points[i + 1].observed_unix - sample.observed_unix >= 2.5)
        return isolated ? <circle className="value-chart-point" key={sample.observed_unix}
          cx={x(seconds(sample))} cy={y(sample.value)} r="2.4" /> : null
      })}
      {replay && selected && selected.id !== playhead?.id && <line className="value-chart-replay-hover"
        x1={x(seconds(selected))} x2={x(seconds(selected))} y1={plot.top} y2={plot.bottom} />}
      {point && <g className={replay ? 'value-chart-quote is-playhead' : selected ? 'value-chart-cursor' : `value-chart-quote${live ? ' is-live' : ''}`}>
        {(replay || selected) && <line x1={x(seconds(point))} x2={x(seconds(point))} y1={plot.top} y2={plot.bottom} />}
        <line x1={!replay && selected ? plot.left : x(seconds(point))} x2={plot.right} y1={y(point.value)} y2={y(point.value)} />
        <circle cx={x(seconds(point))} cy={y(point.value)} r="3.6" />
        <rect x={plot.right + 4} y={y(point.value) - 10} width="64" height="20" rx="4" />
        <text x={plot.right + 36} y={y(point.value) + 4} textAnchor="middle">{point.value.toFixed(4)}</text>
      </g>}
    </svg>
    {selected && <figcaption className="value-chart-inspection">
      <span>{seconds(selected).toFixed(1)} s</span>
      <span>V {selected.value.toFixed(5)}</span>
      <span>{selected.e2e_ms.toFixed(1)} ms</span>
    </figcaption>}
  </figure>
}
