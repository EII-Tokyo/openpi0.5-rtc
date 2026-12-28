import { useEffect, useRef, useState } from 'react'
import { ExposureControl } from './components/ExposureControl'
import { PilotIcon } from './components/PilotIcon'
import { type AppLanguage, translations } from './i18n'
import './pilot-settings.css'

type Settings = {
  session: string | null
  sol_writable: boolean
  layout: View
  value_writable: boolean
  exposure_writable: boolean
  high_writable: boolean
  fast: boolean
  seconds: number | null
  value_enabled: boolean
  value_status: string
  value_ms: number
}
type View = 'focus' | 'quad'
const endpoint = '/api/value-monitor/settings'

function Toggle({ name, active, disabled, change }: {
  name: string, active: boolean, disabled: boolean, change: () => void
}) {
  return <button type="button" className="pilot-toggle" role="switch" aria-label={name}
    aria-checked={active} disabled={disabled} onClick={change}><span /></button>
}

function Interval({ label, unit, min, max, step, value, disabled, save, ja }: {
  label: string, unit: string, min: number, max: number, step: number, value: number | null,
  disabled: boolean, save: (n: number) => Promise<boolean>, ja: boolean
}) {
  const [draft, setDraft] = useState<string | null>(null)
  useEffect(() => { setDraft(null) }, [value])
  return <form className="pilot-setting-row" onSubmit={async e => {
    e.preventDefault()
    if (draft !== null && await save(Number(draft))) setDraft(null)
  }}>
    <label htmlFor={'pilot-time-' + unit}>{label}</label>
    <div className="pilot-time">
      <input type="number" required id={'pilot-time-' + unit} min={min} max={max} step={step}
        value={draft ?? value ?? ''} disabled={disabled} onChange={e => setDraft(e.target.value)} />
      <span>{unit}</span>
      <button type="submit" className="ghost-button" disabled={disabled || !draft || Number(draft) === value}>
        {ja ? '適用' : 'Apply'}
      </button>
    </div>
  </form>
}

export function PilotSettings({ language, cameraView, changeView, savedLayout, close }: {
  language: AppLanguage, cameraView: View, changeView: (v: View) => void, savedLayout: () => void, close: () => void
}) {
  const ja = language === 'ja'
  const t = translations[language]
  const dialog = useRef<HTMLDialogElement>(null)
  const [settings, setSettings] = useState<Settings | null>(null)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const version = useRef(0)
  const writing = useRef(false)
  useEffect(() => {
    const d = dialog.current!
    d.showModal()
    const poll = async () => {
      if (writing.current) return
      const id = ++version.current
      try {
        const response = await fetch(endpoint, {cache:'no-store', signal:AbortSignal.timeout(4500)})
        if (!response.ok) throw Error()
        const data: Settings = await response.json()
        if (id === version.current) {
          changeView(data.layout)
          setSettings(old => {
            if (old && old.session !== data.session) setNotice('')
            return data
          })
          setError('')
        }
      } catch {
        if (id === version.current) setError(ja ? '設定を取得できません' : 'Settings unavailable. Reconnecting…')
      }
    }
    void poll()
    const id = window.setInterval(poll, 2500)
    return () => { ++version.current; clearInterval(id); d.close() }
  }, [ja, changeView])
  async function save(patch: Partial<Settings>) {
    if (writing.current) return false
    writing.current = true
    ++version.current
    setBusy(true)
    setNotice('')
    try {
      const response = await fetch(endpoint, {method:'PUT', headers:{'Content-Type':'application/json','X-Pilot-Settings':'1'},
        body:JSON.stringify(patch), signal:AbortSignal.timeout(5000)})
      if (!response.ok) throw Error()
      const next: Settings = await response.json()
      setSettings(next)
      changeView(next.layout)
      if (patch.layout) savedLayout()
      setNotice(ja ? '保存しました' : 'Saved')
      return true
    } catch {
      setNotice(ja ? '保存できませんでした。設定を確認してください。' : 'Could not save. Check the active model and settings.')
      return false
    } finally {
      writing.current = false
      setBusy(false)
    }
  }
  const locked = busy || !!error || !settings
  const valueLocked = locked || !settings?.value_writable
  const solLocked = locked || !settings?.sol_writable
  const status = settings?.value_status ?? ''
  return <dialog className="pilot-settings" id="pilot-settings" aria-labelledby="pilot-settings-title"
      ref={dialog} onCancel={e => {e.preventDefault(); close()}}>
    <header>
      <h2 id="pilot-settings-title">{ja ? '設定' : 'Settings'}</h2>
      <small role="status">{error || (busy ? (ja ? '保存中…' : 'Saving…') : notice)}</small>
      <button type="button" className="conditioning-close" aria-label={ja ? '設定を閉じる' : 'Close settings'} onClick={close} />
    </header>
    <div className="pilot-settings-content">
      <p className="pilot-global">{ja ? 'この設定は全ブラウザーで共有します。ライブ画面での表示切替はこのタブのみです。' : 'Station defaults apply across browsers. Live view changes stay in this tab.'}</p>
      {!settings && !error && <p>{ (ja ? '読み込み中…' : 'Loading…')}</p>}
      {settings && <>
        <section>
          <h3>Sol</h3>
          <div className="pilot-setting-row"><span>Fast</span>
            <Toggle name="Sol Fast" active={settings.fast} disabled={solLocked}
              change={() => void save({session:settings.session,fast:!settings.fast})} />
          </div>
          <Interval label={ja ? 'リクエスト間隔' : 'Request interval'} unit="s" min={0.2} step={0.1} max={60} ja={ja}
            value={settings.seconds} disabled={solLocked} save={seconds => save({session:settings.session,seconds})} />
          <p>{settings.sol_writable
            ? (ja ? '次のリクエストから適用します。' : 'Applies to the next request.')
            : (ja ? '現在のモデルでは変更できません。' : 'Live settings unavailable for this policy.')}</p>
        </section>
        <section>
          <h3>{ja ? '価値評価' : 'Value function'}</h3>
          <div className="pilot-setting-row"><span>Qwen V/Q · 5,000</span>
            <Toggle name="Value function" active={settings.value_enabled} disabled={valueLocked}
              change={() => void save({value_enabled:!settings.value_enabled})} />
          </div>
          <Interval label={ja ? '評価間隔' : 'Sample interval'} unit="ms" min={200} step={1} max={60000} ja={ja}
            value={settings.value_ms} disabled={valueLocked} save={value_ms => save({value_ms})} />
          <p>{!settings.value_writable ? (ja ? '現在のモデルまたは GPU では使用できません。' : 'Unavailable for this model or GPU. Your settings are saved.') :
            status.includes('error') || status==='gpu_memory' ? (ja ? '評価を停止しました。' : 'Scoring stopped. ') + status :
            !settings.value_enabled ? (ja ? 'オフでも録画と過去の評価を再生できます。' : 'Off. Saved recordings and scores remain available.') :
            status==='loading' ? (ja ? 'モデルを読み込み中…' : 'Loading model…') :
            (ja ? '推論 → 価値評価を開くと評価します。' : 'Open Inference → Value for live scores.')}</p>
        </section>
      </>}
      <section>
        <h3>{ja ? 'カメラ' : 'Cameras'}</h3>
        <div className="pilot-setting-row"><span>{ja ? '画面レイアウト' : 'Layout'}</span>
          <div className="pilot-segment" role="group" aria-label={ja ? 'カメラ表示' : 'Camera layout'}>
            {(['focus','quad'] as const).map(v =>
              <button key={v} type="button" aria-pressed={cameraView === v} disabled={locked} onClick={() => void save({layout:v})}>
                <PilotIcon name={v} />{v === 'focus' ? t.cameraFocus : t.cameraQuad}
              </button>)}
          </div>
        </div>
      </section>
      <ExposureControl language={language} available={!!settings?.exposure_writable && !error}
          highAvailable={!!settings?.high_writable} />
    </div>
  </dialog>
}
