import { useEffect, useRef, useState } from 'react'
import { PilotIcon } from './components/PilotIcon'
import { LiveValueChart, type ValuePoint } from './LiveValueChart'

type Session = { session: string; first_id: number; last_id: number; started_unix: number; ended_unix: number; count: number }
type Frame = { id: number; value: number; requested_unix: number; observed_unix: number; model_ms: number; e2e_ms: number; photos: Record<string, string> }

const cameras = ['cam_high', 'cam_low', 'cam_left_wrist', 'cam_right_wrist']
const words = {
  zh: { session: '评分记录', empty: '还没有保存的照片与分数', error: '无法读到这张评分照片', loading: '正在读取',
    prev: '上一帧', next: '下一帧', play: '播放', pause: '暂停', time: '请求时间', score: 'Value', delay: '收帧到出分',
    chart: '本段评分曲线', timeAxis: '录制时间（秒）', chartError: '无法读取评分曲线',
    views: ['高位', '低位', '左腕', '右腕'] },
  ja: { session: '評価セッション', empty: '保存済みの画像と評価値がありません', error: '画像を読み込めません', loading: '読み込み中',
    prev: '前のフレーム', next: '次のフレーム', play: '再生', pause: '一時停止', time: '評価リクエストの送信時刻', score: '状態価値 V', delay: '画像の受信から評価結果まで',
    chart: 'セッション内の状態価値 V の推移', timeAxis: '経過時間（秒）', chartError: '評価グラフを読み込めませんでした',
    views: ['上部カメラ', '下部カメラ', '左手首', '右手首'] },
  en: { session: 'Scoring session', empty: 'No photos and scores recorded yet', error: 'Could not load the scored photos', loading: 'Loading',
    prev: 'Previous frame', next: 'Next frame', play: 'Play', pause: 'Pause', time: 'Request time', score: 'Value', delay: 'Frame receipt to score',
    chart: 'Session value curve', timeAxis: 'Session time (s)', chartError: 'Could not load the value curve',
    views: ['High', 'Low', 'Left wrist', 'Right wrist'] },
}

const clock = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Asia/Tokyo', hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23',
})
function wallTime(unix: number) {
  return `${clock.format(unix * 1000)}.${String(Math.floor(unix * 1000) % 1000).padStart(3, '0')} JST`
}

export function ValueReplay({ open, language }: { open: boolean; language: string }) {
  const t = language === 'zh' ? words.zh : language === 'ja' ? words.ja : words.en
  const [catalogStatus, setCatalogStatus] = useState<'loading' | 'ready' | 'offline'>('loading')
  const [retry, setRetry] = useState(0)
  const [sessions, setSessions] = useState<Session[]>([])
  const [chosen, setChosen] = useState('')
  const [id, setId] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [frame, setFrame] = useState<Frame | null>(null)
  const [error, setError] = useState(false)
  const [series, setSeries] = useState<{ session: string; points: ValuePoint[] } | null>(null)
  const [seriesError, setSeriesError] = useState(false)
  const lastFetched = useRef({ session: '', id: 0 })
  const selected = sessions.find(session => session.session === chosen) ?? sessions[0]
  const sessionKey = selected?.session
  const lastRecordedId = selected?.last_id
  const cursor = selected ? Math.min(selected.last_id, Math.max(selected.first_id, id)) : 0
  const current = frame?.id === cursor ? frame : null
  const visible = current

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function refresh() {
      try {
        const response = await fetch('/api/value-monitor/sessions', { signal: controller.signal, cache: 'no-store' })
        if (!response.ok) throw new Error('sessions')
        const result: Session[] = await response.json()
        if (!controller.signal.aborted) {
          if (!Array.isArray(result)) throw new Error("Invalid sessions")
          setCatalogStatus('ready')
          setSessions(result)
          if (result.length) setChosen(previous => previous || result[0].session)
        }
      } catch {
        if (!controller.signal.aborted) setCatalogStatus('offline')
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 2000)
      }
    }
    void refresh()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [open, retry])

  useEffect(() => {
    if (!open || !sessionKey || !lastRecordedId) return
    const after = lastFetched.current.session === sessionKey ? lastFetched.current.id : 0
    if (after >= lastRecordedId) return
    const controller = new AbortController()
    setSeriesError(false)
    const query = new URLSearchParams({ session: sessionKey, after: String(after) })
    fetch(`/api/value-monitor/series?${query}`, { signal: controller.signal, cache: 'no-store' })
      .then(response => {
        if (!response.ok) throw new Error('series')
        return response.json()
      }).then((points: ValuePoint[]) => {
        if (controller.signal.aborted) return
        if (!Array.isArray(points)) throw new Error("Invalid score series")
        lastFetched.current = { session: sessionKey, id: points[points.length - 1]?.id ?? after }
        setSeries(previous => ({
          session: sessionKey,
          points: after && previous?.session === sessionKey ? [...previous.points, ...points] : points,
        }))
      }).catch(() => {
        if (!controller.signal.aborted) setSeriesError(true)
      })
    return () => controller.abort()
  }, [open, sessionKey, lastRecordedId])

  useEffect(() => {
    if (!open || !cursor) return
    const controller = new AbortController()
    setError(false)
    fetch(`/api/value-monitor/frame?id=${cursor}`, { signal: controller.signal, cache: 'no-store' })
      .then(response => {
        if (!response.ok) throw new Error('frame')
        return response.json()
      }).then((data: Frame) => {
        if (!controller.signal.aborted) setFrame(data)
      }).catch(() => {
        if (!controller.signal.aborted) { setError(true); setPlaying(false) }
      })
    return () => controller.abort()
  }, [open, cursor])

  useEffect(() => {
    if (!open || !playing || !current || !selected) return
    const timer = setTimeout(() => {
      if (cursor < selected.last_id) setId(cursor + 1)
      else setPlaying(false)
    }, 200)
    return () => clearTimeout(timer)
  }, [open, playing, current, cursor, selected?.last_id])

  useEffect(() => {
    if (!open) setPlaying(false)
  }, [open])

  function seek(next: number) {
    setPlaying(false)
    setId(next)
  }

  if (!selected) {
    const offline = catalogStatus === 'offline'
    const ja = language === 'ja'
    return <div className="im-service" role="status">
      <PilotIcon name="focus" />
      <h3>{offline ? (ja ? '評価セッションに接続できません' : 'Scoring sessions unavailable') :
        catalogStatus === 'loading' ? t.loading : t.empty}</h3>
      {offline && <>
        <p>{ja ? '2 秒ごとに自動で再接続します。' : 'Reconnecting every 2 seconds.'}</p>
        <button type="button" className="ghost-button" onClick={() => setRetry(n => n + 1)}>
          {ja ? '再接続' : 'Retry'}
        </button>
      </>}
    </div>
  }
  return <div className="value-replay">
    <label>{t.session} <select value={selected.session} onChange={event => {
      setChosen(event.target.value)
      seek(0)
    }}>
      {sessions.map(session => <option key={session.session} value={session.session}>
        {wallTime(session.started_unix)} · {session.count}
      </option>)}
    </select></label>
    <div className="value-replay-toolbar">
      <button className="ghost-button" type="button" onClick={() => seek(cursor - 1)} disabled={cursor <= selected.first_id}>{t.prev}</button>
      <button className="ghost-button" type="button" onClick={() => {
        if (!playing && cursor === selected.last_id) setId(selected.first_id)
        setPlaying(!playing)
      }}>{playing ? t.pause : t.play}</button>
      <button className="ghost-button" type="button" onClick={() => seek(cursor + 1)} disabled={cursor >= selected.last_id}>{t.next}</button>
      <span>{cursor - selected.first_id + 1} / {selected.count}</span>
    </div>
    <input type="range" aria-label={t.session} min={selected.first_id} max={selected.last_id}
      value={cursor} onChange={event => seek(Number(event.target.value))} />
    <LiveValueChart key={selected.session} points={series?.session === selected.session ? series.points : []}
      origin={selected.started_unix} end={selected.ended_unix} live={false}
      label={t.chart} timeLabel={t.timeAxis} emptyLabel={seriesError ? t.chartError : t.loading} valueLabel={language === 'ja' ? '状態価値 V' : undefined}
      replay={{ playheadId: visible?.id ?? 0, onSeek: seek }} />
    {visible ? <>
      <dl className="value-monitor-metrics">
        <div><dt>{t.time}</dt><dd>{wallTime(visible.requested_unix)}</dd></div>
        <div><dt>{t.score}</dt><dd>{visible.value.toFixed(5)}</dd></div>
        <div><dt>{t.delay}</dt><dd>{visible.e2e_ms.toFixed(1)} ms</dd></div>
      </dl>
      <div className="value-replay-views">
        {cameras.map((camera, index) => <figure key={camera}>
          <img src={`data:image/png;base64,${visible.photos[camera]}`} alt={t.views[index]} width="256" height="192" />
          <figcaption>{t.views[index]}</figcaption>
        </figure>)}
      </div>
    </> : <p role="status">{error ? t.error : t.loading}</p>}
  </div>
}
