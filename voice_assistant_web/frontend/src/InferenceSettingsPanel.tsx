import { useEffect, useState } from 'react'
import { apiBase } from './services/api'
import { MistakeConditioning } from './MistakeConditioning'
import type { AppLanguage } from './i18n'


type Settings = { operator: string | null; rating: number | null; camera_low_position: 'front' | 'rear' | null }
type CaptureOperator = { value: string; label: string }
type ResponseSettings = Settings & { operators: string[]; capture_operators?: CaptureOperator[] }
type Props = Settings & { open: boolean; language: AppLanguage }

export function InferenceSettingsPanel({ operator, rating, camera_low_position, open, language }: Props) {
  const t = (en: string, ja: string) => language === 'ja' ? ja : en
  const [value, setValue] = useState<Settings>({ operator: null, rating: null, camera_low_position: null })
  const [saved, setSaved] = useState<Settings | null>(null)
  const [operators, setOperators] = useState<string[]>([])
  const [captureOperators, setCaptureOperators] = useState<CaptureOperator[]>([])
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<'loading' | 'loaded' | 'saved' | 'loadError' | 'saveError'>('loading')
  const [failed, setFailed] = useState(false)
  const accept = (data: ResponseSettings) => {
    const settings = { operator: data.operator, rating: data.rating, camera_low_position: data.camera_low_position ?? null }
    setOperators(data.operators)
    setCaptureOperators(data.capture_operators ?? [])
    setValue(settings)
    setSaved(settings)
  }

  const load = async () => {
    setBusy(true)
    try {
      const response = await fetch(`${apiBase}/api/inference-settings`)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      accept(await response.json())
      setMessage('loaded')
      setFailed(false)
    } catch {
      setFailed(true)
      setMessage('loadError')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => { void load() }, [])

  const save = async () => {
    setBusy(true)
    try {
      const response = await fetch(`${apiBase}/api/inference-settings`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(value),
      })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      accept(await response.json())
      setMessage('saved')
      setFailed(false)
    } catch {
      setFailed(true)
      setMessage('saveError')
    } finally {
      setBusy(false)
    }
  }

  const messages = {
    loading: t('Loading…', '読み込み中…'),
    loaded: t('Changes apply on the next inference.', '変更は次の推論から反映されます。'),
    saved: t('Saved for the next inference.', '保存しました。次の推論から反映されます。'),
    loadError: t('Could not load inference settings. Retry to edit.', '推論条件を読み込めませんでした。再読み込みしてください。'),
    saveError: t('Could not save. The previous settings are still in use.', '保存できませんでした。前の設定が引き続き使用されます。'),
  }
  const unspecified = t('Unspecified', '指定なし')
  const positionLabel = (position: Settings['camera_low_position']) => position === 'front'
    ? t('Near side of the workbench', '作業台の手前側')
    : position === 'rear' ? t('Far side of the workbench', '作業台の奥側') : unspecified
  const captureSelection = captureOperators.find(option => option.value === value.operator)
  const activeCapture = captureOperators.find(option => option.value === operator)
  const dirty = saved !== null && (saved.operator !== value.operator || saved.rating !== value.rating || saved.camera_low_position !== value.camera_low_position)
  return (
    <section aria-label={t('Inference conditions', '推論条件')}>
      <div className="conditioning-body">
        <MistakeConditioning open={open} language={language} />
        <fieldset className="conditioning-fieldset" disabled={!saved || busy}>
          <legend>{t('Lower camera position', '下部カメラの設置位置')}</legend>
          <div className="conditioning-operators">
            {([null, 'front', 'rear'] as const).map(position => (
              <label className="conditioning-option" key={position ?? 'unset'}>
                <input className="conditioning-radio" type="radio" name="camera-low-position"
                  checked={value.camera_low_position === position}
                  onChange={() => setValue({ ...value, camera_low_position: position })} />
                <span className="conditioning-person">
                  <span className="conditioning-person-text">
                    <strong>{position === 'front' ? t('Near side', '手前側') : position === 'rear' ? t('Far side', '奥側') : unspecified}</strong>
                    <small>{position ? positionLabel(position) : t('No camera position override', 'カメラの設置位置を指定しません')}</small>
                  </span>
                  <span className="conditioning-check" aria-hidden="true" />
                </span>
              </label>
            ))}
          </div>
        </fieldset>
        <fieldset className="conditioning-fieldset" disabled={!saved || busy}>
          <legend>{t('Operator', '操作者')}</legend>
          <div className="conditioning-operators">
            {[null, ...operators].map(name => (
              <label className="conditioning-option" key={name ?? 'unspecified'}>
                <input className="conditioning-radio" type="radio" name="inference-operator"
                  value={name ?? ''} checked={value.operator === name}
                  onChange={() => setValue({ ...value, operator: name })} />
                <span className="conditioning-person">
                  <span className={`conditioning-avatar${name ? '' : ' unspecified'}`} aria-hidden="true">
                    {name ? name.split(' ').map(part => part[0]).join('') : '—'}
                  </span>
                  <span className="conditioning-person-text">
                    <strong>{name ?? unspecified}</strong>
                    {!name && <small>{t('No operator condition', '操作者を指定しません')}</small>}
                  </span>
                  <span className="conditioning-check" aria-hidden="true" />
                </span>
              </label>
            ))}
          </div>
          {captureOperators.length > 0 && (
            <div className="conditioning-capture-operator">
              <label htmlFor="inference-capture-operator">{t('Real-robot rollout operator', '実機データ収集時の操作者')}</label>
              <select id="inference-capture-operator" value={captureSelection?.value ?? ''}
                onChange={event => setValue({ ...value, operator: event.target.value || null })}>
                <option value="">{t('Select a capture model', '収集時のモデルを選択')}</option>
                {captureOperators.map(option => (
                  <option key={option.value} value={option.value}>{option.label}</option>
                ))}
              </select>
              {captureSelection && <small title={captureSelection.value}>{captureSelection.value}</small>}
            </div>
          )}
        </fieldset>
        <fieldset className="conditioning-fieldset" disabled={!saved || busy}>
          <legend>{t('Rating', '評価')}</legend>
          <div className="conditioning-rating-header">
            <span>{value.rating === null ? t('No rating selected', '評価の指定なし') : `${t('Selected', '選択中')} · ${value.rating} / 5`}</span>
            <button className="conditioning-clear" type="button" disabled={value.rating === null}
              onClick={() => setValue({ ...value, rating: null })}>{t('Clear', '解除')}</button>
          </div>
          <div className="conditioning-rating">
            {[1, 2, 3, 4, 5].map(score => (
              <label className="conditioning-option" key={score}>
                <input className="conditioning-radio" type="radio" name="inference-rating" aria-label={`${t('Rating', '評価')} ${score}`}
                  value={score} checked={value.rating === score}
                  onChange={() => setValue({ ...value, rating: score })} />
                <span className="conditioning-score">{score}</span>
              </label>
            ))}
          </div>
          <div className="conditioning-scale"><span>{t('Lower', '低い')}</span><span>{t('Higher', '高い')}</span></div>
        </fieldset>
      </div>
      <div className="conditioning-footer">
        <button className="conditioning-save" type="button" disabled={!saved || busy || !dirty}
          onClick={() => void save()}>{busy ? t('Saving…', '保存中…') : t('Apply', '適用')}</button>
        {failed && !saved && <button className="ghost-button" type="button" disabled={busy}
          onClick={() => void load()}>{t('Retry', '再読み込み')}</button>}
        <p className={`conditioning-status${failed ? ' error' : ''}`} role={failed ? 'alert' : 'status'}>
          {dirty && !failed ? t('Unsaved changes', '未保存の変更があります') : messages[message]}
        </p>
        <div className="conditioning-active">
          <span className="conditioning-eyebrow">{t('ACTIVE TASK', '実行中のタスクに適用された条件')}</span>
          <span>{activeCapture?.label ?? operator ?? t('Unspecified operator', '操作者の指定なし')} <span aria-hidden="true">·</span> {rating === null ? t('No rating', '評価の指定なし') : `${t('Rating', '評価')} ${rating}`}</span>
          <span>{t('Lower camera', '下部カメラ')} · {positionLabel(camera_low_position)}</span>
        </div>
      </div>
    </section>
  )
}
