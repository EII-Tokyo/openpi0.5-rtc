import { PilotIcon } from './components/PilotIcon'
import { memo, useEffect, useMemo, useState } from 'react'
import './recording-review.css'

type Recording = {
  id: string
  started_unix: number
  ended_unix: number
  recorded_steps: number
  policy_step: number | null
  value_count: number
}
type Point = {
  id: number
  observed_unix: number
  value: number
  q: number | null
  first_step: number | null
  last_step: number | null
  alignment_ms: number | null
  horizon_ms: number | null
}
type Series = {
  recording: Recording
  points: Point[]
  status: string
  eligible: number | null
  completed: number
}
type Frame = { id: number; observed_unix: number; photos: Record<string, string> }

const cameras = ['cam_high', 'cam_low', 'cam_left_wrist', 'cam_right_wrist'] as const
const copy = {
  en: {
    title: 'Recording review',
    recording: 'Recording',
    cameraTitle: 'Synchronized cameras',
    cameras: ['High', 'Low', 'Left wrist', 'Right wrist'],
    chart: 'V and Q over time',
    v: 'V · Observation',
    q: 'Q · Observation + dispatched actions',
    delta: 'Q − V',
    loading: 'Loading recordings…',
    loadingScores: 'Loading scores…',
    loadingFrame: 'Loading frame…',
    noRecordings: 'No recordings available',
    noScores: 'No archived scores for this recording.',
    loadError: 'Could not load recordings.',
    frameError: 'Could not load this frame.',
    noAction: 'Q uses the next 50 dispatched actions from the selected observation.',
    partial: 'No scores',
    qPending: 'Q scoring',
    qDone: 'Q scored',
    qUnavailable: 'Q not scored',
    qPaused: 'Q scoring paused for robot inference',
    qError: 'Q scoring interrupted',
    zoom: 'Zoom to 30 s',
    reset: 'Full recording',
    play: 'Play',
    pause: 'Pause',
    previous: 'Previous frame',
    next: 'Next frame',
    scrub: 'Replay frame',
    steps: 'recorded steps',
    policy: 'Policy step',
    actions: 'Actions',
    alignment: 'Alignment',
  },
  ja: {
    title: '録画の振り返り',
    recording: '録画データ',
    cameraTitle: '同時刻のカメラ画像',
    cameras: ['上部カメラ', '下部カメラ', '左手首', '右手首'],
    chart: 'V と Q の推移',
    v: 'V · 観測からの評価',
    q: 'Q · 観測と動作指令からの評価',
    delta: 'Q − V',
    loading: '録画を読み込み中…',
    loadingScores: '評価データを読み込み中…',
    loadingFrame: 'フレームを読み込み中…',
    noRecordings: '再生できる録画がありません',
    noScores: 'この録画には評価データがありません。',
    loadError: '録画の読み込みに失敗しました。',
    frameError: 'フレームの読み込みに失敗しました。',
    noAction: 'Q の計算には、選択した観測と、それに続く実際に送信した 50 ステップ分の動作指令を使用します。',
    partial: '評価なし',
    qPending: 'Q を計算中',
    qDone: 'Q 計算済み',
    qUnavailable: 'Q 未計算',
    qPaused: '実機の推論中は Q の計算を一時停止',
    qError: 'Q の計算が中断されました',
    zoom: '30 秒間を拡大',
    reset: '全体表示',
    play: '再生',
    pause: '一時停止',
    previous: '前のフレーム',
    next: '次のフレーム',
    scrub: '再生フレーム',
    steps: '記録ステップ',
    policy: 'モデルのステップ',
    actions: '動作指令',
    alignment: '時刻差',
  },
  zh: {
    title: '录像复盘',
    recording: '录像',
    cameraTitle: '四路同帧画面',
    cameras: ['高位', '低位', '左腕', '右腕'],
    chart: 'V 与 Q 曲线',
    v: 'V · 画面',
    q: 'Q · 画面与实际下发动作',
    delta: 'Q − V',
    loading: '正在读取录像…',
    loadingScores: '正在读取评分…',
    loadingFrame: '正在读取画面…',
    noRecordings: '没有可用录像',
    noScores: '这段录像没有存档评分。',
    loadError: '读取录像失败。',
    frameError: '读取这帧画面失败。',
    noAction: 'Q 使用选中画面之后连续 50 步实际下发的动作。',
    partial: '无评分',
    qPending: '正在计算 Q',
    qDone: 'Q 已评分',
    qUnavailable: 'Q 未评分',
    qPaused: '真机推理中，Q 评分已暂停',
    qError: 'Q 评分中断',
    zoom: '放大到 30 秒',
    reset: '查看全程',
    play: '播放',
    pause: '暂停',
    previous: '上一帧',
    next: '下一帧',
    scrub: '选择回放帧',
    steps: '步已录制',
    policy: '策略步数',
    actions: '动作',
    alignment: '对齐',
  },
}
export const recordingReviewTitle = (language: string) => getCopy(language).title
const getCopy = (language: string) => (language === 'ja' ? copy.ja : language === 'zh' ? copy.zh : copy.en)

function elapsed(seconds: number, precise = false) {
  const ms = Math.max(0, Math.round(seconds * 1000))
  const minutes = String(Math.floor(ms / 60000)).padStart(2, '0')
  const remainder = String(Math.floor(ms / 1000) % 60).padStart(2, '0')
  return `${minutes}:${remainder}${precise ? '.' + String(ms % 1000).padStart(3, '0') : ''}`
}

async function read<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(`/api/value-monitor/${path}`, { signal, cache: 'no-store' })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json()
}

const activeScoring = (status: string) => ['queued', 'scoring', 'paused_for_robot'].includes(status)
const axis = { width: 520, height: 292, left: 47, right: 496, top: 12, bottom: 260 }

function RecordingChart({
  data,
  point,
  zoom,
  seek,
  label,
}: {
  data: Series
  point?: Point
  zoom: [number, number] | null
  seek: (index: number) => void
  label: string
}) {
  const start = data.recording.started_unix
  const [from, until] = zoom ?? [0, Math.max(1, data.recording.ended_unix - start)]
  const graph = useMemo(() => {
    const shown = data.points.filter(
      (entry) => entry.observed_unix - start >= from && entry.observed_unix - start <= until,
    )
    const scores = shown.flatMap((entry) => (entry.q === null ? [entry.value] : [entry.value, entry.q]))
    const low = scores.length ? Math.min(...scores) : -1
    const high = scores.length ? Math.max(...scores) : 0
    const margin = Math.max(0.025, (high - low) * 0.1)
    const min = low - margin
    const max = Math.min(0, high + margin)
    const x = (time: number) => axis.left + ((time - from) / (until - from)) * (axis.right - axis.left)
    const y = (value: number) => axis.bottom - ((value - min) / (max - min)) * (axis.bottom - axis.top)
    function trace(field: 'value' | 'q') {
      let last = -Infinity
      let path = ''
      for (const item of shown) {
        const time = item.observed_unix - start
        const score = item[field]
        if (score === null) {
          last = -Infinity
          continue
        }
        const xy = `${x(time).toFixed(2)} ${y(score).toFixed(2)}`
        // A short stroke keeps an isolated sample visible without bridging a capture gap.
        path += time - last > 0.65 ? `M${xy}h.01` : `L${xy}`
        last = time
      }
      return path
    }
    return { min, max, x, y, v: trace('value'), q: trace('q') }
  }, [data.points, from, until, start])
  const pointTime = point ? point.observed_unix - start : from
  const shownPoint = point && pointTime >= from && pointTime <= until
  return (
    <svg
      className="vq-recording-plot"
      viewBox={`0 0 ${axis.width} ${axis.height}`}
      role="img"
      aria-label={label}
      onClick={(event) => {
        const rect = event.currentTarget.getBoundingClientRect()
        const position = Math.max(
          0,
          Math.min(1, (((event.clientX - rect.left) * axis.width) / rect.width - axis.left) / (axis.right - axis.left)),
        )
        const time = start + from + position * (until - from)
        let nearest = 0
        data.points.forEach((entry, index) => {
          if (Math.abs(entry.observed_unix - time) < Math.abs(data.points[nearest].observed_unix - time))
            nearest = index
        })
        seek(nearest)
      }}
    >
      {Array.from({ length: 5 }, (_, i) => graph.min + ((graph.max - graph.min) * i) / 4).map((value) => (
        <g key={value} className="vq-recording-gridline">
          <line x1={axis.left} x2={axis.right} y1={graph.y(value)} y2={graph.y(value)} />
          <text x={axis.left - 7} y={graph.y(value) + 4} textAnchor="end">
            {value.toFixed(2)}
          </text>
        </g>
      ))}
      {Array.from({ length: 6 }, (_, i) => from + ((until - from) * i) / 5).map((time) => (
        <g key={time} className="vq-recording-gridline">
          <line x1={graph.x(time)} x2={graph.x(time)} y1={axis.top} y2={axis.bottom} />
          <text x={graph.x(time)} y={axis.height - 9} textAnchor="middle">
            {elapsed(time)}
          </text>
        </g>
      ))}
      <path className="vq-recording-v" d={graph.v} />
      <path className="vq-recording-q" d={graph.q} />
      {shownPoint && (
        <g className="vq-recording-playhead">
          <line x1={graph.x(pointTime)} x2={graph.x(pointTime)} y1={axis.top} y2={axis.bottom} />
          <circle className="vq-recording-v" cx={graph.x(pointTime)} cy={graph.y(point.value)} r="4" />
          {point.q !== null && (
            <circle className="vq-recording-q" cx={graph.x(pointTime)} cy={graph.y(point.q)} r="4" />
          )}
        </g>
      )}
    </svg>
  )
}

export const RecordingReview = memo(function RecordingReview({
  language,
  initialRollout,
}: {
  language: string
  initialRollout: string | null
}) {
  const t = getCopy(language)
  const locale = language === 'zh' ? 'zh-CN' : language === 'ja' ? 'ja-JP' : 'en-GB'
  const date = new Intl.DateTimeFormat(locale, {
    timeZone: 'Asia/Tokyo',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
  })
  const count = new Intl.NumberFormat(locale)
  const [retry, setRetry] = useState(0)
  const [catalog, setCatalog] = useState<Recording[] | null>(null)
  const [focus, setFocus] = useState<string | null>(null)
  const [stepFilter, setStepFilter] = useState('')
  const [recordingId, setRecordingId] = useState(initialRollout ?? '')
  const [series, setSeries] = useState<Series | null>(null)
  const [selected, setSelected] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [zoomed, setZoomed] = useState(false)
  const [frame, setFrame] = useState<Frame | null>(null)
  const [fetchError, setFetchError] = useState(false)
  const [frameError, setFrameError] = useState(false)

  const steps = useMemo(
    () =>
      [...new Set((catalog ?? []).map((r) => r.policy_step).filter((s): s is number => s != null))].sort(
        (a, b) => a - b,
      ),
    [catalog],
  )
  const choices = catalog?.filter((r) => !stepFilter || String(r.policy_step) === stepFilter)
  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    async function refresh() {
      try {
        const items = await read<Recording[]>('recordings', controller.signal)
        if (controller.signal.aborted) return
        if (!Array.isArray(items)) throw new Error('Invalid recording catalog')
        setCatalog(items)
        setStepFilter((previous) => (items.some((item) => String(item.policy_step) === previous) ? previous : ''))
        setFetchError(false)
        setRecordingId((previous) => (items.some((item) => item.id === previous) ? previous : (items[0]?.id ?? '')))
      } catch {
        if (!controller.signal.aborted) setFetchError(true)
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 30000)
      }
    }
    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [retry])
  const activeId = choices?.some((item) => item.id === recordingId) ? recordingId : (choices?.[0]?.id ?? '')
  useEffect(() => {
    setSelected(0)
    setPlaying(false)
    setZoomed(false)
    setFrame(null)
    setFrameError(false)
  }, [activeId])
  useEffect(() => {
    if (!activeId) return
    const controller = new AbortController()
    let timer: number | undefined
    async function refresh() {
      try {
        const data = await read<Series>(`recording?rollout=${encodeURIComponent(activeId)}`, controller.signal)
        if (controller.signal.aborted) return
        if (data.recording?.id !== activeId || !Array.isArray(data.points)) throw new Error('Invalid recording')
        setSeries(data)
        setFetchError(false)
        if (activeScoring(data.status)) timer = window.setTimeout(refresh, 5000)
      } catch {
        if (controller.signal.aborted) return
        setFetchError(true)
        timer = window.setTimeout(refresh, 5000)
      }
    }
    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [activeId])

  const data = series?.recording.id === activeId ? series : null
  const points = data?.points
  const point = points?.[selected]
  const frameId = point?.id
  useEffect(() => {
    if (frameId == null) return
    const controller = new AbortController()
    setFrameError(false)
    const debounce = window.setTimeout(() => {
      read<Frame>(`frame?id=${frameId}`, controller.signal)
        .then((result) => {
          if (!controller.signal.aborted) setFrame(result)
        })
        .catch(() => {
          if (!controller.signal.aborted) setFrameError(true)
        })
    }, 30)
    return () => {
      controller.abort()
      window.clearTimeout(debounce)
    }
  }, [frameId])
  useEffect(() => {
    if (!playing || !point || !points || (frame?.id !== frameId && !frameError)) return
    const next = points[selected + 1]
    if (!next) {
      setPlaying(false)
      return
    }
    const delay = Math.max(125, Math.min(600, (next.observed_unix - point.observed_unix) * 1000))
    const timer = window.setTimeout(() => setSelected(selected + 1), delay)
    return () => window.clearTimeout(timer)
  }, [playing, point, points, selected, frame?.id, frameId, frameError])

  const duration = data ? data.recording.ended_unix - data.recording.started_unix : 0
  const time = point && data ? point.observed_unix - data.recording.started_unix : 0
  // Keep the review window fixed until the playhead leaves it during playback.
  const [zoomStart, setZoomStart] = useState(0)
  const left = time >= zoomStart && time <= zoomStart + 30 ? zoomStart : Math.max(0, Math.min(duration - 30, time - 15))
  const zoom: [number, number] | null = zoomed && duration > 30 ? [left, left + 30] : null
  useEffect(() => {
    if (zoomed && left !== zoomStart) setZoomStart(left)
  }, [left, zoomed, zoomStart])

  const photos = frame && frame.id === frameId ? frame : null
  const capacity = points?.length ?? 0
  const complete = data?.status === 'complete'
  const qStatus =
    data?.status === 'error'
      ? t.qError
      : data?.status === 'paused_for_robot'
        ? t.qPaused
        : complete
          ? t.qDone
          : data && activeScoring(data.status)
            ? t.qPending
            : t.qUnavailable
  const seek = (index: number) => {
    setPlaying(false)
    setSelected(index)
  }
  const delta = point?.q == null ? null : point.q - point.value

  if (!catalog && fetchError)
    return (
      <section className="im-block im-service" role="status">
        <PilotIcon name="play" />
        <h3>{t.loadError}</h3>
        <p>
          {language === 'ja'
            ? '録画サービスに接続できません。30 秒ごとに再接続します。'
            : 'The replay service is offline. Retrying every 30 seconds.'}
        </p>
        <button className="ghost-button" type="button" onClick={() => setRetry((n) => n + 1)}>
          {language === 'ja' ? '再接続' : 'Retry'}
        </button>
      </section>
    )
  return (
    <section className="vq-recording" aria-label={t.title}>
      <header className="vq-recording-header">
        <div>
          <h3>
            <PilotIcon name="play" />
            {t.title}
          </h3>
          <p>
            {data
              ? [
                  elapsed(duration),
                  `${count.format(data.recording.recorded_steps)} ${t.steps}`,
                  data.recording.policy_step ? `${t.policy} ${count.format(data.recording.policy_step)}` : null,
                ]
                  .filter(Boolean)
                  .join(' · ')
              : catalog?.length
                ? t.loadingScores
                : catalog
                  ? t.noRecordings
                  : t.loading}
          </p>
        </div>
        <div className="im-selectors">
          {steps.length > 0 && (
            <label>
              {t.policy}
              <select
                value={stepFilter}
                onChange={(e) => {
                  setStepFilter(e.target.value)
                  seek(0)
                  setZoomed(false)
                }}
              >
                <option value="">{language === 'ja' ? 'すべて' : 'All steps'}</option>
                {steps.map((step) => (
                  <option value={step} key={step}>
                    {count.format(step)}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label>
            {t.recording}
            <select
              value={activeId}
              disabled={!choices?.length}
              onChange={(event) => {
                seek(0)
                setZoomed(false)
                setRecordingId(event.target.value)
              }}
            >
              {!choices?.length && <option value="">{catalog ? t.noRecordings : t.loading}</option>}
              {choices?.map((item) => (
                <option key={item.id} value={item.id}>
                  {date.format(item.started_unix * 1000)} JST · {elapsed(item.ended_unix - item.started_unix)}
                  {item.value_count ? '' : ` · ${t.partial}`}
                </option>
              ))}
            </select>
          </label>
        </div>
      </header>
      {fetchError && (
        <p className="vq-recording-error" role="alert">
          {t.loadError}
        </p>
      )}
      {catalog && !catalog.length ? (
        <div className="im-block im-service">
          <PilotIcon name="record" />
          <h3>{t.noRecordings}</h3>
        </div>
      ) : (
        <div className="vq-recording-columns">
          <section className="vq-recording-card vq-recording-cameras" aria-label={t.cameraTitle}>
            <div className="im-heading">
              <h4>{t.cameraTitle}</h4>
              <div className="im-camera-choices">
                <button
                  type="button"
                  aria-pressed={focus === null}
                  onClick={() => setFocus(null)}
                  aria-label={t.cameraTitle}
                >
                  <PilotIcon name="quad" />
                </button>
                {cameras.map((key, i) => (
                  <button key={key} type="button" aria-pressed={focus === key} onClick={() => setFocus(key)}>
                    {t.cameras[i]}
                  </button>
                ))}
              </div>
            </div>
            <p>
              {photos
                ? `${date.format(photos.observed_unix * 1000)} JST`
                : frameError
                  ? t.frameError
                  : frameId
                    ? t.loadingFrame
                    : '—'}
            </p>
            <div className="vq-recording-camera-grid" data-focus={!!focus}>
              {cameras.map((camera, i) => (
                <figure key={camera} data-camera={camera} hidden={!!focus && focus !== camera}>
                  {photos?.photos[camera] && (
                    <img alt={t.cameras[i]} src={`data:image/png;base64,${photos.photos[camera]}`} />
                  )}
                  <figcaption>{t.cameras[i]}</figcaption>
                </figure>
              ))}
            </div>
            <p className="vq-recording-alignment">
              {point?.first_step != null && point.last_step != null
                ? `${t.actions} #${point.first_step}–${point.last_step} · ${t.alignment} ${point.alignment_ms?.toFixed(1)} ms · ${point.horizon_ms?.toFixed(0)} ms`
                : t.noAction}
            </p>
          </section>
          <section className="vq-recording-card vq-recording-scores" aria-label={t.chart}>
            <header>
              <div>
                <h4>{t.chart}</h4>
                <p role="status">
                  {capacity
                    ? `V ${count.format(capacity)} · ${qStatus}${
                        data?.eligible ? ` ${count.format(data.completed)} / ${count.format(data.eligible)}` : ''
                      }`
                    : data
                      ? t.noScores
                      : t.loadingScores}
                </p>
              </div>
              <button
                className="pilot-inline-button vq-recording-zoom"
                type="button"
                aria-pressed={zoomed}
                disabled={duration <= 30 || capacity < 2}
                onClick={() => {
                  setZoomStart(Math.max(0, Math.min(duration - 30, time - 15)))
                  setZoomed(!zoomed)
                }}
              >
                <PilotIcon name="zoom" />
                {zoomed ? t.reset : t.zoom}
              </button>
            </header>
            <dl className="vq-recording-metrics">
              <div>
                <dt>{t.v}</dt>
                <dd>{point?.value.toFixed(5) ?? '—'}</dd>
              </div>
              <div>
                <dt>{t.q}</dt>
                <dd>{point?.q?.toFixed(5) ?? '—'}</dd>
              </div>
              <div>
                <dt>{t.delta}</dt>
                <dd>{delta === null ? '—' : `${delta > 0 ? '+' : ''}${delta.toFixed(5)}`}</dd>
              </div>
            </dl>
            {data && capacity ? (
              <RecordingChart data={data} point={point} zoom={zoom} seek={seek} label={t.chart} />
            ) : (
              <div className="vq-recording-empty">{data ? t.noScores : '—'}</div>
            )}
            <div className="vq-recording-transport">
              <input
                type="range"
                aria-label={t.scrub}
                min={0}
                max={Math.max(0, capacity - 1)}
                value={selected}
                disabled={capacity < 2}
                onChange={(event) => seek(Number(event.target.value))}
              />
              <div>
                <span className="vq-recording-buttons">
                  <button
                    type="button"
                    aria-label={t.previous}
                    title={t.previous}
                    disabled={selected === 0}
                    onClick={() => seek(selected - 1)}
                  >
                    <PilotIcon name="previous" />
                  </button>
                  <button
                    type="button"
                    disabled={capacity < 2}
                    aria-pressed={playing}
                    onClick={() => {
                      if (!playing && selected >= capacity - 1) setSelected(0)
                      setPlaying(!playing)
                    }}
                  >
                    <PilotIcon name={playing ? 'pause' : 'play'} />
                    {playing ? t.pause : t.play}
                  </button>
                  <button
                    type="button"
                    aria-label={t.next}
                    title={t.next}
                    disabled={selected >= capacity - 1}
                    onClick={() => seek(selected + 1)}
                  >
                    <PilotIcon name="next" />
                  </button>
                </span>
                <span className="vq-recording-counter">
                  {elapsed(time, true)}
                  {capacity > 0 && (
                    <small>
                      {count.format(selected + 1)} / {count.format(capacity)}
                    </small>
                  )}
                </span>
              </div>
            </div>
          </section>
        </div>
      )}
    </section>
  )
})
