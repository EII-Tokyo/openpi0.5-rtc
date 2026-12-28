import { useEffect, useState } from 'react'
import { PilotIcon } from './components/PilotIcon'
import './value-monitor.css'

import { LiveValueChart, WINDOW_SECONDS, type ValuePoint } from './LiveValueChart'

type Snapshot = {
  status: string
  step: number
  target_interval_ms: number
  server_unix: number
  points: ValuePoint[]
  replay_benchmark: {
    samples: number
    model_ms_p50: number
    model_ms_p95: number
    score_ms_p50: number
    score_ms_p95: number
  } | null
}

const copy = {
  zh: {
    title: '实时 Value',
    value: '状态价值 V',
    model: '模型推理',
    endToEnd: '收帧到出分',
    replay: '回放基准',
    samples: '次',
    waiting: '等待四路实时画面',
    loading: '正在加载 5,000 步模型',
    stale: '相机缺少新帧',
    skew: '四路相机时间差过大',
    live: '实时评分',
    last: '上次收到的分数',
    error: '评分服务异常',
    unreachable: '无法连接评分服务',
    chart: '实时状态价值 V',
    time: '时间（秒）',
    empty: '等待实时评分',
    target: '目标间隔',
  },
  ja: {
    title: 'リアルタイム評価',
    value: '状態価値 V',
    model: 'モデル推論',
    endToEnd: '画像の受信から評価結果まで',
    replay: '録画データでの性能計測',
    samples: '件',
    waiting: '4 台のカメラからの画像待ち',
    loading: '5,000 ステップのモデルを読み込み中',
    stale: 'カメラ画像が更新されていません',
    skew: 'カメラ画像の時刻差が許容範囲を超えています',
    live: 'リアルタイム評価',
    last: '最後に取得した評価値',
    error: '評価エラー',
    unreachable: '評価サービスに接続できません',
    chart: '状態価値 V の推移（リアルタイム）',
    time: '経過時間（秒）',
    empty: '評価を待機中',
    target: '目標間隔',
  },
  en: {
    title: 'Live value',
    value: 'State value V',
    model: 'Model inference',
    endToEnd: 'Frame receipt to score',
    replay: 'Replay benchmark',
    samples: 'samples',
    waiting: 'Waiting for four live cameras',
    loading: 'Loading the 5,000-step model',
    stale: 'Camera frames are stale',
    skew: 'Camera timestamps are too far apart',
    live: 'Scoring live',
    last: 'Last received score',
    error: 'Scoring error',
    unreachable: 'Value service unreachable',
    chart: 'Live state value V',
    time: 'Time (s)',
    empty: 'Waiting for a live score',
    target: 'Target interval',
  },
}

export function ValueMonitorPanel({ open, language }: { open: boolean; language: string }) {
  const [snapshot, setSnapshot] = useState<(Snapshot & { origin: number | null }) | null>(null)
  const [unreachable, setUnreachable] = useState(false)
  const [retry, setRetry] = useState(0)
  const t = language === 'zh' ? copy.zh : language === 'ja' ? copy.ja : copy.en

  useEffect(() => {
    if (!open) return
    let active = true
    let after = 0
    let pollingMs = 250
    let timer: ReturnType<typeof setTimeout>
    let request: AbortController
    async function refresh() {
      request = new AbortController()
      const deadline = setTimeout(() => request.abort(), 3500)
      try {
        const response = await fetch(`/api/value-monitor?after=${after}`, { cache: 'no-store', signal: request.signal })
        if (!response.ok) throw new Error('Value monitor unavailable')
        const data: Snapshot = await response.json()
        if (typeof data.status !== 'string' || (data.status !== 'off' && !Array.isArray(data.points)))
          throw new Error('Invalid value response')
        if (active) {
          pollingMs = data.status === 'off' ? 2500 : 250
          if (data.status === 'off') {
            after = 0
            setSnapshot({ ...data, points: [], origin: null })
            setUnreachable(false)
            return
          }
          after = Math.max(after, ...data.points.map((point) => point.id))
          setSnapshot((previous) => {
            if (previous && (previous.step !== data.step || previous.server_unix > data.server_unix)) previous = null
            const cutoff = data.server_unix - WINDOW_SECONDS
            const kept = (previous?.points ?? []).filter((point) => point.observed_unix >= cutoff)
            const known = new Map(kept.map((point) => [point.id, point]))
            for (const point of data.points) {
              if (point.observed_unix >= cutoff) known.set(point.id, point)
            }
            const points = [...known.values()].sort((a, b) => a.observed_unix - b.observed_unix)
            return { ...data, points, origin: previous?.origin ?? points[0]?.observed_unix ?? null }
          })
          setUnreachable(false)
        }
      } catch {
        if (active) {
          setUnreachable(true)
          pollingMs = 5000
        }
      } finally {
        clearTimeout(deadline)
        if (active) timer = setTimeout(refresh, pollingMs)
      }
    }
    void refresh()
    return () => {
      active = false
      clearTimeout(timer)
      request.abort()
    }
  }, [open, retry])

  const points = snapshot?.points ?? []
  const latest = points[points.length - 1]
  const state = snapshot?.status ?? 'ready'
  const isLive = Boolean(
    !unreachable && state === 'live' && latest && snapshot && snapshot.server_unix - latest.observed_unix < 4,
  )
  const status = unreachable
    ? t.unreachable
    : state === 'off'
      ? language === 'ja'
        ? '評価はオフです'
        : 'Scoring off'
      : state.startsWith('stale:')
        ? `${t.stale} · ${state.slice(6)}`
        : state === 'loading'
          ? t.loading
          : state === 'camera_skew'
            ? t.skew
            : state.endsWith('error') || state === 'gpu_memory'
              ? t.error
              : isLive
                ? t.live
                : t.waiting
  const benchmark = snapshot?.replay_benchmark

  return (
    <section className="value-monitor-panel im-block" aria-label={t.title}>
      <div className="im-heading">
        <h3>
          <PilotIcon name="actions" />
          Qwen V/Q{snapshot?.step ? ' · ' + snapshot.step : ''}
        </h3>
        <p className="value-monitor-status" role="status">
          <span className={isLive ? 'is-live' : ''} aria-hidden="true" />
          {status}
        </p>
      </div>
      {snapshot?.target_interval_ms ? (
        <div className="im-segments">
          <span>
            {t.target} {snapshot.target_interval_ms} ms
          </span>
        </div>
      ) : null}
      {!latest ? (
        <div className="im-service" role="status">
          <PilotIcon name="actions" />
          <h3>{unreachable ? t.unreachable : state === 'off' ? status : t.empty}</h3>
          <p>
            {unreachable
              ? language === 'ja'
                ? '5 秒ごとに自動で再接続します。'
                : 'Reconnecting every 5 seconds.'
              : state === 'off'
                ? language === 'ja'
                  ? '設定から価値評価を有効にできます。'
                  : 'Enable the value function in Settings to see live scores.'
                : status}
          </p>
          {unreachable && (
            <button type="button" className="ghost-button" onClick={() => setRetry((n) => n + 1)}>
              {language === 'ja' ? '再接続' : 'Retry'}
            </button>
          )}
        </div>
      ) : (
        <>
          <dl className="value-monitor-metrics">
            <div>
              <dt>{t.value}</dt>
              <dd>{latest?.value.toFixed(5) ?? '—'}</dd>
            </div>
            <div>
              <dt>{t.model}</dt>
              <dd>{latest ? `${latest.model_ms.toFixed(1)} ms` : '—'}</dd>
            </div>
            <div>
              <dt>{t.endToEnd}</dt>
              <dd>{latest ? `${latest.e2e_ms.toFixed(1)} ms` : '—'}</dd>
            </div>
          </dl>
          {latest && !isLive && <small>{t.last}</small>}
          <LiveValueChart
            points={points}
            origin={snapshot?.origin ?? null}
            end={snapshot?.server_unix ?? 0}
            live={isLive}
            label={t.chart}
            timeLabel={t.time}
            emptyLabel={t.empty}
            valueLabel={language === 'ja' ? '状態価値 V' : undefined}
          />
        </>
      )}
      {benchmark && (
        <p className="value-monitor-benchmark">
          {t.replay} · {benchmark.samples} {t.samples} · {t.model} P50 / P95 {benchmark.model_ms_p50.toFixed(1)} /{' '}
          {benchmark.model_ms_p95.toFixed(1)} ms
        </p>
      )}
    </section>
  )
}
