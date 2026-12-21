import { useCallback, useEffect, useRef, useState } from 'react'
import { apiBase } from '../services/api'
import { AppLanguage, translations } from '../i18n'
import { PilotIcon } from './PilotIcon'

type CameraExposure = { exposure_ms: number; auto_exposure: boolean; gain: number; min_ms: number; max_ms: number; writable: boolean; auto_exposure_writable: boolean }
type Snapshot = { cameras: Record<string, CameraExposure> }
type ActualFrame = { actual_exposure_ms: number | null; frame_number: number | null; received_unix: number; fresh: boolean; auto_exposure: boolean | null; error: string | null }
type ActualSnapshot = { cameras: Record<string, ActualFrame> }
type Change = { camera: string; exposure_ms?: number; auto_exposure?: boolean }
const cameras = [
  ['cam_high', 'high'], ['cam_low', 'low'],
  ['cam_left_wrist', 'leftWrist'], ['cam_right_wrist', 'rightWrist'],
] as const

export function ExposureControl({ language }: { language: AppLanguage }) {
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
        const response = await fetch(`${apiBase}/api/cameras/exposure`, {
          method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(change),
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
      } catch (err) { if (alive.current && version === generation.current) setError(String(err)) }
    }
    void refresh()
    const interval = window.setInterval(() => { void refresh() }, 10000)
    return () => { alive.current = false; pending.current = null; window.clearInterval(interval); window.clearTimeout(timer.current) }
  }, [accept])

  const selected = snapshot ? (target === 'all' ? Object.values(snapshot.cameras) : [snapshot.cameras[target]].filter(Boolean)) : []
  const min = selected.length ? Math.max(...selected.map(c => c.min_ms)) : 1
  const max = selected.length ? Math.min(...selected.map(c => c.max_ms)) : 165
  const anyAuto = selected.some(c => c.auto_exposure)
  const allAuto = selected.length > 0 && selected.every(c => c.auto_exposure)
  const mixed = selected.some(c => c.auto_exposure !== selected[0]?.auto_exposure || (!anyAuto && c.exposure_ms !== selected[0]?.exposure_ms))
  const disabled = !selected.length || min > max || selected.some(c => !c.writable)
  const autoDisabled = !selected.length || saving || selected.some(c => !c.auto_exposure_writable)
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

  return <section className="exposure-control" aria-labelledby="camera-exposure-heading">
    <div className="exposure-settings">
      <h3 id="camera-exposure-heading" className="exposure-heading">
        <span className="exposure-symbol"><PilotIcon name="exposure" /></span>
        {ja ? 'カメラ露光' : 'Camera exposure'}
      </h3>
      <select aria-label={ja ? '調整するカメラ' : 'Camera to adjust'} value={target} disabled={saving}
        onChange={event => chooseCamera(event.target.value)}>
        <option value="all">{ja ? '全カメラ' : 'All cameras'}</option>
        {cameras.map(([key, label]) => <option key={key} value={key}>{t[label]}</option>)}
      </select>
      <div className="pilot-segment exposure-mode" role="group" aria-label={ja ? '露光モード' : 'Exposure mode'}>
        <button type="button" disabled={autoDisabled} aria-pressed={allAuto} onClick={() => changeMode(true)}>
          {ja ? '自動' : 'Auto'}
        </button>
        <button type="button" disabled={autoDisabled} aria-pressed={selected.length > 0 && !anyAuto}
          onClick={() => changeMode(false)}>{ja ? '手動' : 'Manual'}</button>
      </div>
      {(saving || !snapshot || mixed) && <span role="status" className="exposure-status">
        {saving ? (ja ? '適用中…' : 'Applying…')
          : !snapshot ? (ja ? '読み込み中…' : 'Reading…') : (ja ? '設定がカメラごとに異なります' : 'Mixed')}
      </span>}
    </div>

    <div className="exposure-readouts">
      <span className="exposure-label exposure-actual-label">{ja ? '実測露光時間' : 'Frame exposure'}</span>
      <div className="exposure-readout-grid" role="group" aria-label={ja ? '各カメラの実測露光時間' : 'Actual frame exposure by camera'}>
        {cameras.map(([name, label], index) => {
          const frame = actual?.cameras[name]
          const measured = frame?.fresh && frame.actual_exposure_ms !== null
            ? frame.actual_exposure_ms.toFixed(2) : null
          const unavailable = ja ? '計測値なし' : 'No fresh reading'
          const title = `${t[label]} · ${measured === null ? unavailable : `${measured} ms`}`
          return <button className="exposure-readout" type="button" key={name} disabled={saving}
            aria-pressed={target === name} title={title}
            aria-label={`${ja ? 'カメラを選択' : 'Select camera'} · ${title}`} onClick={() => chooseCamera(name)}>
            <span>{shortNames[index]}</span>
            <strong>{measured ?? '—'}{measured !== null && <span className="exposure-unit">ms</span>}</strong>
          </button>
        })}
      </div>
    </div>

    {selected.length > 0 && !anyAuto && <form className="exposure-manual" onSubmit={event => {
      event.preventDefault()
      if (canApply) changed(inputValue, true)
    }}>
      <label htmlFor="exposure-slider" className="exposure-label">{ja ? '露光時間の設定' : 'Set exposure'}</label>
      <input id="exposure-slider" type="range" min={min} max={max} step="1" value={draft}
        aria-label={inputLabel} aria-valuetext={`${draft} ms`} disabled={disabled}
        onPointerDown={() => { dragging.current = true }} onPointerUp={() => { dragging.current = false; void flush() }}
        onPointerCancel={() => { dragging.current = false; void flush() }} onBlur={() => { dragging.current = false; void flush() }}
        onChange={event => changed(Number(event.target.value))} />
      <div className="exposure-entry">
        <label className="exposure-number">
          <input aria-label={inputLabel} aria-invalid={invalidInput} type="number" inputMode="decimal"
            min={min} max={max} step="any" value={typedExposure ?? draft}
            disabled={disabled || saving} onChange={event => setTypedExposure(event.target.value)} />
          <span>ms</span>
        </label>
        <button type="submit" className="ghost-button" disabled={!canApply}>{ja ? '適用' : 'Apply'}</button>
      </div>
    </form>}
    {error && <small className="exposure-error" role="alert">{ja ? 'カメラの露光設定を処理できませんでした。 ' : ''}{error}</small>}
  </section>
}
