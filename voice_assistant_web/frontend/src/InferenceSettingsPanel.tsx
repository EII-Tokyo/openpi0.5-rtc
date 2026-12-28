import { useEffect, useState } from 'react'
import { apiBase } from './services/api'
import { RuntimeFields, Heading } from './InferenceParts'
import { MistakeConditioning } from './MistakeConditioning'
import type { AppLanguage } from './i18n'

type Settings = { operator: string | null; rating: number | null; camera_low_position: 'front' | 'rear' | null }
type CaptureOperator = { value: string; label: string }
type ResponseSettings = Settings & { operators: string[]; capture_operators?: CaptureOperator[] }
type Props = Settings & {
  open: boolean
  language: AppLanguage
  live: boolean
  hasReport: boolean
  onDirty: (v: boolean) => void
}

export function InferenceSettingsPanel({
  operator,
  rating,
  camera_low_position,
  open,
  language,
  live,
  hasReport,
  onDirty,
}: Props) {
  const t = (en: string, ja: string) => (language === 'ja' ? ja : en)
  const [value, setValue] = useState<Settings>({ operator: null, rating: null, camera_low_position: null })
  const [saved, setSaved] = useState<Settings | null>(null)
  const [operators, setOperators] = useState<string[]>([])
  const [captureOperators, setCaptureOperators] = useState<CaptureOperator[]>([])
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<'loading' | 'loaded' | 'saved' | 'loadError' | 'saveError'>('loading')
  const [failed, setFailed] = useState(false)
  const accept = (data: ResponseSettings) => {
    const settings = {
      operator: data.operator,
      rating: data.rating,
      camera_low_position: data.camera_low_position ?? null,
    }
    setOperators(data.operators)
    setCaptureOperators(data.capture_operators ?? [])
    setValue(settings)
    setSaved(settings)
  }

  const dirty =
    saved !== null &&
    (saved.operator !== value.operator ||
      saved.rating !== value.rating ||
      saved.camera_low_position !== value.camera_low_position)
  useEffect(() => onDirty(dirty), [dirty, onDirty])
  const [retry, setRetry] = useState(0)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    // The web app can outlive a backend restart. Refresh on opening without
    // discarding edits or fetching over an in-flight Apply.
    if (!open || dirty || busy) return
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 6000)
    let active = true
    let timer: number | undefined
    setLoading(true)
    void (async () => {
      try {
        const response = await fetch(`${apiBase}/api/inference-settings`, {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data: ResponseSettings = await response.json()
        if (!active) return
        accept(data)
        setMessage('loaded')
        setFailed(false)
      } catch {
        if (!active) return
        setFailed(true)
        setMessage('loadError')
        timer = window.setTimeout(() => setRetry((n) => n + 1), 3000)
      } finally {
        window.clearTimeout(timeout)
        if (active) setLoading(false)
      }
    })()
    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timeout)
      window.clearTimeout(timer)
    }
  }, [open, retry])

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
    loadError: t(
      'Could not load inference settings. Retry to edit.',
      '推論条件を読み込めませんでした。再読み込みしてください。',
    ),
    saveError: t(
      'Could not save. The previous settings are still in use.',
      '保存できませんでした。前の設定が引き続き使用されます。',
    ),
  }
  const unspecified = t('Unspecified', '指定なし')
  const positionLabel = (position: Settings['camera_low_position']) =>
    position === 'front'
      ? t('Near side of the workbench', '作業台の手前側')
      : position === 'rear'
        ? t('Far side of the workbench', '作業台の奥側')
        : unspecified
  const captureSelection = captureOperators.find((option) => option.value === value.operator)
  const activeCapture = captureOperators.find((option) => option.value === operator)
  return (
    <section className="im-settings" aria-label={t('Inference conditions', '推論条件')}>
      {hasReport && (
        <RuntimeFields
          ja={language === 'ja'}
          live={live}
          values={{ operator: activeCapture?.label ?? operator, rating, camera_low_position }}
        />
      )}
      {message === 'loadError' && !saved ? (
        <section className="im-block im-service">
          <h3>{t('Conditions unavailable', '推論条件を取得できません')}</h3>
          <p>{t('Reconnecting to the settings service every 3 seconds.', '3 秒ごとに設定サービスに再接続します。')}</p>
          <button className="ghost-button" type="button" onClick={() => setRetry((n) => n + 1)}>
            {t('Retry', '再接続')}
          </button>
        </section>
      ) : (
        <div className="im-block im-edit">
          <Heading icon="parameters" title={t('Next inference', '次回の推論')}>
            {dirty && (
              <button
                className="im-link"
                type="button"
                disabled={busy}
                onClick={() => {
                  if (saved) setValue(saved)
                  setFailed(false)
                  setMessage('loaded')
                  setRetry((n) => n + 1)
                }}
              >
                {t('Discard changes', '変更を破棄')}
              </button>
            )}
          </Heading>
          <div className="im-choices">
            <fieldset className="conditioning-fieldset" disabled={!saved || busy || loading || message === 'loadError'}>
              <legend>{t('Operator', '操作者')}</legend>
              <div className="conditioning-operators operator-choices">
                {[null, ...operators].map((name) => (
                  <label className="conditioning-option" key={name ?? 'unspecified'}>
                    <input
                      className="conditioning-radio"
                      type="radio"
                      name="inference-operator"
                      value={name ?? ''}
                      checked={value.operator === name}
                      onChange={() => setValue({ ...value, operator: name })}
                    />
                    <span className="conditioning-person">
                      <span className={`conditioning-avatar${name ? '' : ' unspecified'}`} aria-hidden="true">
                        {name
                          ? name
                              .split(' ')
                              .map((part) => part[0])
                              .join('')
                          : '—'}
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
                  <label htmlFor="inference-capture-operator">
                    {t('Real-robot rollout operator', '実機データ収集時の操作者')}
                  </label>
                  <select
                    id="inference-capture-operator"
                    value={captureSelection?.value ?? ''}
                    onChange={(event) => setValue({ ...value, operator: event.target.value || null })}
                  >
                    <option value="">{t('Select a capture model', '収集時のモデルを選択')}</option>
                    {captureOperators.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                  {captureSelection && <small title={captureSelection.value}>{captureSelection.value}</small>}
                </div>
              )}
            </fieldset>

            <fieldset className="conditioning-fieldset" disabled={!saved || busy || loading || message === 'loadError'}>
              <legend>{t('Lower camera position', '下部カメラの設置位置')}</legend>
              <div className="conditioning-operators">
                {([null, 'front', 'rear'] as const).map((position) => (
                  <label className="conditioning-option" key={position ?? 'unset'}>
                    <input
                      className="conditioning-radio"
                      type="radio"
                      name="camera-low-position"
                      checked={value.camera_low_position === position}
                      onChange={() => setValue({ ...value, camera_low_position: position })}
                    />
                    <span className="conditioning-person">
                      <span className="conditioning-person-text">
                        <strong>
                          {position === 'front'
                            ? t('Near side', '手前側')
                            : position === 'rear'
                              ? t('Far side', '奥側')
                              : unspecified}
                        </strong>
                        <small>
                          {position
                            ? positionLabel(position)
                            : t('No camera position override', 'カメラの設置位置を指定しません')}
                        </small>
                      </span>
                      <span className="conditioning-check" aria-hidden="true" />
                    </span>
                  </label>
                ))}
              </div>
            </fieldset>
            <fieldset className="conditioning-fieldset" disabled={!saved || busy || loading || message === 'loadError'}>
              <legend>{t('Rating', '評価')}</legend>
              <div className="conditioning-rating-header">
                <span>
                  {value.rating === null
                    ? t('No rating selected', '評価の指定なし')
                    : `${t('Selected', '選択中')} · ${value.rating} / 5`}
                </span>
                <button
                  className="conditioning-clear"
                  type="button"
                  disabled={value.rating === null}
                  onClick={() => setValue({ ...value, rating: null })}
                >
                  {t('Clear', '解除')}
                </button>
              </div>
              <div className="conditioning-rating">
                {[1, 2, 3, 4, 5].map((score) => (
                  <label className="conditioning-option" key={score}>
                    <input
                      className="conditioning-radio"
                      type="radio"
                      name="inference-rating"
                      aria-label={`${t('Rating', '評価')} ${score}`}
                      value={score}
                      checked={value.rating === score}
                      onChange={() => setValue({ ...value, rating: score })}
                    />
                    <span className="conditioning-score">{score}</span>
                  </label>
                ))}
              </div>
              <div className="conditioning-scale">
                <span>{t('Lower', '低い')}</span>
                <span>{t('Higher', '高い')}</span>
              </div>
            </fieldset>
          </div>
          <div className="im-apply">
            <button
              className="conditioning-save"
              type="button"
              disabled={!saved || busy || loading || !dirty || message === 'loadError'}
              onClick={() => void save()}
            >
              {busy ? t('Saving…', '保存中…') : t('Apply', '適用')}
            </button>
            {message === 'loadError' && (
              <button className="ghost-button" type="button" disabled={busy} onClick={() => setRetry((n) => n + 1)}>
                {t('Retry', '再読み込み')}
              </button>
            )}
            <p className={`conditioning-status${failed ? ' error' : ''}`} role={failed ? 'alert' : 'status'}>
              {dirty && !failed ? t('Unsaved changes', '未保存の変更があります') : messages[message]}
            </p>
          </div>
        </div>
      )}
      <MistakeConditioning open={open} language={language} />
    </section>
  )
}
