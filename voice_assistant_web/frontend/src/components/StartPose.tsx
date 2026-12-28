import { useEffect, useRef, useState } from 'react'
import { AppLanguage, translations } from '../i18n'
import { apiBase } from '../services/api'
import './StartPose.css'

type Pose = 'default' | 'long_jia'
type Snapshot = { pose: Pose; measured: Pose | 'other' | 'unknown' | 'moving' | null }
const endpoint = apiBase + '/api/twist-start-pose'

export function StartPose({ language }: { language: AppLanguage }) {
  const [state, setState] = useState<Snapshot | null>(null)
  const [saving, setSaving] = useState(false)
  const [failed, setFailed] = useState(false)
  const request = useRef<AbortController | null>(null)
  const writing = useRef(false)
  const ja = language === 'ja'
  const title = ja ? 'ホーム復帰先' : 'Home target'
  const name = (pose: Pose) => pose === 'long_jia' ? 'Long Jia' : ja ? '標準' : 'Default'

  async function sync(pose?: Pose) {
    if (writing.current || (!pose && request.current)) return
    request.current?.abort()
    const ctl = new AbortController()
    request.current = ctl
    const timeout = window.setTimeout(() => ctl.abort(), 3200)
    if (pose) {
      writing.current = true
      setSaving(true)
      setFailed(false)
    }
    try {
      const result = await fetch(endpoint, {
        method: pose ? 'PUT' : 'GET', cache: 'no-store', signal: ctl.signal,
        ...(pose && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pose }) }),
      })
      if (!result.ok) throw new Error('start pose unavailable')
      const data: Snapshot = await result.json()
      if (request.current === ctl) {
        setState(data)
        if (pose && data.pose !== pose) setFailed(true)
      }
    } catch {
      if (request.current === ctl) {
        if (pose) setFailed(true)
        setState(last => last && { ...last, measured: null })
      }
    } finally {
      window.clearTimeout(timeout)
      if (request.current === ctl) {
        request.current = null
        writing.current = false
        setSaving(false)
      }
    }
  }

  useEffect(() => {
    function read() { if (!document.hidden) void sync() }
    read()
    const id = window.setInterval(read, 1200)
    document.addEventListener('visibilitychange', read)
    return () => {
      window.clearInterval(id)
      document.removeEventListener('visibilitychange', read)
      request.current?.abort()
      request.current = null
    }
  }, [])

  if (!state || (!state.measured && !failed)) return null
  const { measured, pose } = state
  const home = translations[language].taskShortLabels['4']
  const at = measured === 'default' || measured === 'long_jia'
  const actual = at ? (ja ? '現在 ' : 'At ') + name(measured) : ''
  const hint = failed ? (ja ? '保存できませんでした' : 'Could not save selection')
    : saving ? (ja ? '保存中…' : 'Saving…')
    : measured === 'moving' ? (ja ? '移動中…' : 'Moving to start pose…')
    : measured === 'unknown' ? (ja ? '関節データ待ち' : 'Waiting for joint feedback')
    : measured === pose ? actual
    : [actual, ja ? home + 'で移動' : 'Press ' + home + ' to move'].filter(Boolean).join(' · ')

  return <div className="twist-pose">
    <div className="twist-pose-row">
      <strong>{title}</strong>
      <div role="group" aria-label={title}>
        {(['default', 'long_jia'] as const).map(p =>
          <button type="button" key={p} aria-pressed={pose === p}
            disabled={saving || !measured || measured === 'moving'}
            onClick={() => { if (p !== pose || failed) void sync(p) }}>{name(p)}</button>)}
      </div>
    </div>
    <small role="status" className={failed ? 'pose-error' : ''}>{hint}</small>
  </div>
}
