import { useCallback, useEffect, useRef, useState } from 'react'
import { apiBase } from '../services/api'
import { AppLanguage, translations } from '../i18n'

type CameraExposure = { exposure_ms: number; auto_exposure: boolean; gain: number; min_ms: number; max_ms: number; writable: boolean; auto_exposure_writable: boolean }
type Snapshot = { cameras: Record<string, CameraExposure> }
type ActualFrame = { actual_exposure_ms: number | null; frame_number: number | null; received_unix: number; fresh: boolean; auto_exposure: boolean | null; error: string | null }
type ActualSnapshot = { cameras: Record<string, ActualFrame> }
type Change = { camera: string; exposure_ms?: number; auto_exposure?: boolean }
const cameras = [
  ['cam_high', 'high'], ['cam_low', 'low'],
  ['cam_left_wrist', 'leftWrist'], ['cam_right_wrist', 'rightWrist'],
] as const

export function ExposureControl({ language, available, highAvailable }: { language: AppLanguage, available: boolean, highAvailable: boolean }) {
  const ja = language === 'ja'
  const t = translations[language]
  const [target, setTarget] = useState('all')
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [actual, setActual] = useState<ActualSnapshot | null>(null)
  const [draft, setDraft] = useState(30)
  const [typedExposure, setTypedExposure] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const pending = useRef<Change | null>(null)
  const busy = useRef(false)
  const alive = useRef(false)
  const dragging = useRef(false)
  const timer = useRef<number>()
  const generation = useRef(0)
  const targetRef = useRef(target)
  targetRef.current = target

  const accept = useCallback((data: Snapshot) => {
    if (!alive.current) return
    setSnapshot(data)
    if (!pending.current && !dragging.current) {
      const name = targetRef.current === 'all' ? 'cam_high' : targetRef.current
      if (data.cameras[name]) setDraft(data.cameras[name].exposure_ms)
    }
  }, [])

  const flush = useCallback(async () => {
    window.clearTimeout(timer.current)
    if (busy.current || !pending.current) return
    busy.current = true
    try {
      while (alive.current && pending.current) {
        const change = pending.current
        pending.current = null
        generation.current++
        const response = await fetch('/api/value-monitor/settings', {
          method: 'PUT', headers: { 'Content-Type': 'application/json', 'X-Pilot-Settings': '1' },
          body: JSON.stringify({exposure:change}),
          signal: AbortSignal.timeout(10000),
        })
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`)
        accept(data)
        if (alive.current) setError('')
      }
    } catch (err) {
      pending.current = null
      if (alive.current) setError(String(err))
    } finally {
      busy.current = false
      if (alive.current) setSaving(false)
    }
  }, [accept])

  useEffect(() => {
    let active = true
    let reading = false
    const refreshActual = async () => {
      if (reading) return
      reading = true
      try {
        const response = await fetch(`${apiBase}/api/cameras/exposure/actual`, { cache: 'no-store', signal: AbortSignal.timeout(2500) })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (active) setActual(data)
      } catch { if (active) setActual(null) }
      finally { reading = false }
    }
    void refreshActual()
    const interval = window.setInterval(() => { void refreshActual() }, 500)
    return () => { active = false; window.clearInterval(interval) }
  }, [])

  useEffect(() => {
    alive.current = true
    const refresh = async () => {
      if (busy.current || pending.current || dragging.current) return
      const version = generation.current
      try {
        const response = await fetch(`${apiBase}/api/cameras/exposure`, { cache: 'no-store', signal: AbortSignal.timeout(10000) })
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`)
        if (alive.current && version === generation.current && !pending.current && !busy.current) {
          accept(data)
          setError('')
        }
      } catch {
        if (alive.current && version === generation.current) setSnapshot(null)
      }
    }
    void refresh()
    const interval = window.setInterval(() => { void refresh() }, 10000)
    return () => { alive.current = false; pending.current = null; window.clearInterval(interval); window.clearTimeout(timer.current) }
  }, [accept])

  const unsupported = (name: string) => !available || !snapshot || (name === 'all'
    ? !highAvailable || cameras.some(([id]) => !snapshot.cameras[id]?.auto_exposure_writable)
    : (name === 'cam_high' && !highAvailable) || !snapshot.cameras[name]?.auto_exposure_writable)
  const selected = snapshot ? (target === 'all' ? Object.values(snapshot.cameras) : [snapshot.cameras[target]].filter(Boolean)) : []
  const min = selected.length ? Math.max(...selected.map(c => c.min_ms)) : 1
  const max = selected.length ? Math.min(...selected.map(c => c.max_ms)) : 165
  const anyAuto = selected.some(c => c.auto_exposure)
  const allAuto = selected.length > 0 && selected.every(c => c.auto_exposure)
  const mixed = selected.some(c => c.auto_exposure !== selected[0]?.auto_exposure || (!anyAuto && c.exposure_ms !== selected[0]?.exposure_ms))
  const disabled = unsupported(target) || !selected.length || min > max || selected.some(c => !c.writable)
  const autoDisabled = unsupported(target) || !selected.length || saving || selected.some(c => !c.auto_exposure_writable)
  const inputLabel = ja ? '露光時間（ミリ秒）' : 'Exposure time in milliseconds'
  const inputValue = typedExposure === null ? draft : Number(typedExposure)
  const invalidInput = typedExposure !== null && (!typedExposure.trim()
    || !Number.isFinite(inputValue) || inputValue < min || inputValue > max)

  const chooseCamera = (name: string) => {
    setTarget(name)
    setTypedExposure(null)
    const camera = name === 'all' ? 'cam_high' : name
    if (snapshot?.cameras[camera]) setDraft(snapshot.cameras[camera].exposure_ms)
  }
  const changed = (value: number, immediate = false) => {
    setDraft(value); setTypedExposure(null); setSaving(true); setError('')
    pending.current = { camera: target, exposure_ms: value }
    window.clearTimeout(timer.current)
    if (immediate) void flush()
    else timer.current = window.setTimeout(() => { void flush() }, 250)
  }
  const changeMode = (automatic: boolean) => {
    if (autoDisabled || (automatic ? allAuto : !anyAuto)) return
    dragging.current = false
    setTypedExposure(null)
    setSaving(true); setError('')
    pending.current = { camera: target, auto_exposure: automatic }
    void flush()
  }
  const shortNames = ja ? ['上部', '下部', '左手首', '右手首'] : ['High', 'Low', 'L wrist', 'R wrist']
  const canApply = !disabled && !saving && !invalidInput && (typedExposure !== null || mixed)
    && (inputValue !== draft || mixed)

  const mixedModes = anyAuto && !allAuto
  return <section aria-labelledby="camera-exposure-heading">
    <h3 id="camera-exposure-heading">{ja ? 'カメラ露光' : 'Camera exposure'}</h3>
    <div className="pilot-setting-row">
      <label htmlFor="pilot-exposure-camera">{ja ? '対象カメラ' : 'Camera'}</label>
      <select id="pilot-exposure-camera" value={target} disabled={saving || !available || !snapshot}
        onChange={event => chooseCamera(event.target.value)}>
        <option value="all" disabled={unsupported("all")}>{ja ? '全カメラ' : 'All cameras'}</option>
        {cameras.map(([key, label]) => <option key={key} value={key} disabled={unsupported(key)}>{t[label]}</option>)}
      </select>
    </div>
    <div className="pilot-setting-row">
      <span id="pilot-exposure-mode">{ja ? '露光モード' : 'Mode'}</span>
      <div className="pilot-segment" role="group" aria-labelledby="pilot-exposure-mode">
        <button type="button" disabled={autoDisabled} aria-pressed={allAuto} onClick={() => changeMode(true)}>
          {ja ? '自動' : 'Auto'}
        </button>
        <button type="button" disabled={autoDisabled} aria-pressed={selected.length > 0 && !anyAuto}
          onClick={() => changeMode(false)}>{ja ? '手動' : 'Manual'}</button>
      </div>
    </div>
    {selected.length > 0 && !anyAuto && <form onSubmit={event => {
      event.preventDefault()
      if (canApply) changed(inputValue, true)
    }}>
      <div className="pilot-setting-row">
        <label htmlFor="pilot-exposure-ms">{ja ? '露光時間' : 'Exposure time'}</label>
        <div className="pilot-time">
          <input id="pilot-exposure-ms" aria-invalid={invalidInput} type="number" inputMode="decimal"
            min={min} max={max} step="any" value={typedExposure ?? draft}
            disabled={disabled || saving} onChange={event => setTypedExposure(event.target.value)} />
          <span>ms</span>
          <button type="submit" className="ghost-button" disabled={!canApply}>{ja ? '適用' : 'Apply'}</button>
        </div>
      </div>
      <input className="pilot-exposure-range" type="range" min={min} max={max} step="1" value={draft}
        aria-label={inputLabel} aria-valuetext={`${draft} ms`} disabled={disabled}
        onPointerDown={() => { dragging.current = true }} onPointerUp={() => { dragging.current = false; void flush() }}
        onPointerCancel={() => { dragging.current = false; void flush() }} onBlur={() => { dragging.current = false; void flush() }}
        onChange={event => changed(Number(event.target.value))} />
    </form>}
    {unsupported(target) && <p>{ja ? 'このカメラの露光は変更できません。' : 'Exposure unavailable for this selection.'}</p>}
    {!unsupported(target) && (saving || mixed) && <p role="status">
      {saving ? (ja ? '適用中…' : 'Applying…')
        : !snapshot ? (ja ? '読み込み中…' : 'Reading…')
        : mixedModes ? (ja ? 'カメラごとにモードが異なります' : 'Cameras use different modes.')
        : (ja ? 'カメラごとに露光時間が異なります' : 'Exposure times differ across cameras.')}
    </p>}
    <p id="pilot-exposure-live">{ja ? '実測露光時間' : 'Live exposure'}</p>
    <div className="pilot-exposure-live" role="group" aria-labelledby="pilot-exposure-live">
      {cameras.map(([name, label], index) => {
        const frame = actual?.cameras[name]
        const measured = !unsupported(name) && frame?.fresh && frame.actual_exposure_ms !== null
          ? frame.actual_exposure_ms.toFixed(2) : null
        const title = t[label] + ' · ' + (measured === null ? (ja ? '計測値なし' : 'No fresh reading') : measured + ' ms')
        return <button type="button" key={name} disabled={saving || unsupported(name)} aria-pressed={target === name}
          title={title} aria-label={title} onClick={() => chooseCamera(name)}>
          <span>{shortNames[index]}</span>
          <span>{measured === null ? '—' : measured + ' ms'}</span>
        </button>
      })}
    </div>
    {error && <p className="error-text" role="alert">{error}</p>}
  </section>
}
