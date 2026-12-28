import { useEffect, useState } from 'react'
import { apiBase } from './services/api'
import type { AppLanguage } from './i18n'

const endpoint = `${apiBase}/api/mistake-conditioning`

type Option = {
  id: string
  mistake: string
  shortcut?: string
}
type Status = {
  selected_id: string
  runtime: { selected_id: string; mode: string } | null
}
type Catalog = Status & { options: Option[] }

export function MistakeConditioning({ open, language }: { open: boolean; language: AppLanguage }) {
  const t = (en: string, ja: string) => language === 'ja' ? ja : en
  const [retry,setRetry]=useState(0)
  const [options, setOptions] = useState<Option[]>([])
  const [status, setStatus] = useState<Status | null>(null)
  const [search, setSearch] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<'load' | 'save' | null>(null)
  const errorText = error === 'load'
    ? t('Could not load the Mistake catalog.', '失敗動作の一覧を読み込めませんでした。')
    : t('Could not save the Mistake selection.', '失敗動作の選択を保存できませんでした。')

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const load = async () => {
      const response = await fetch(endpoint, { signal: controller.signal, cache: 'no-store' })
      if (!response.ok) throw new Error('Could not load the Mistake catalog.')
      const catalog: Catalog = await response.json()
      setOptions(catalog.options)
      setStatus(catalog)
      setError(null)
    }
    void load().catch(() => {
      if (!controller.signal.aborted) setError('load')
    })
    return () => controller.abort()
  }, [open,retry])

  useEffect(() => {
    if (!open || !options.length || busy) return
    let polling = false
    const controller = new AbortController()
    const timer = window.setInterval(async () => {
      if (polling) return
      polling = true
      try {
        const response = await fetch(`${endpoint}/status`, { signal: controller.signal, cache: 'no-store' })
        if (response.ok) setStatus(await response.json())
      } catch {
        // The selection is durable even when the status request fails.
      } finally {
        polling = false
      }
    }, 2000)
    return () => {
      controller.abort()
      window.clearInterval(timer)
    }
  }, [open, options.length, busy])

  const choose = async (id: string) => {
    setBusy(true)
    setError(null)
    try {
      const response = await fetch(endpoint, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ option_id: id }),
      })
      if (!response.ok) throw new Error('Could not save the Mistake selection.')
      setStatus(await response.json())
    } catch {
      setError('save')
    } finally {
      setBusy(false)
    }
  }

  const selected = options.find(option => option.id === status?.selected_id)
  const query = search.trim().toLowerCase()
  const visible = options.filter(option => option === selected
    || `${option.mistake} ${option.shortcut ?? ''}`.toLowerCase().includes(query))
  if (!open) return null
  if (error==='load') return <div className="im-state" role="alert">{errorText}<button className="im-link" type="button" onClick={()=>setRetry(n=>n+1)}>{t('Retry','再接続')}</button></div>
  if (!selected) return null

  return (
    <fieldset className="conditioning-fieldset mistake-conditioning" disabled={busy}>
      <legend>{t('Mistake · 58-repo', '失敗動作（Mistake） · 58-repo')}</legend>
      <p className="im-instant">{t('Each selection saves immediately, independently of Apply.','選択するたびに「適用」とは別に自動保存されます。')}</p>
      <div className="mistake-shortcuts">
        {options.filter(option => option.shortcut).map(option => (
          <button key={option.id} className="ghost-button" type="button"
            aria-pressed={option.id === selected.id} onClick={() => void choose(option.id)}>
            {option.shortcut}
          </button>
        ))}
      </div>
      <label htmlFor="mistake-search">{t('Search mistakes', '失敗動作を検索')}</label>
      <input id="mistake-search" type="search" value={search} onChange={event => setSearch(event.target.value)}
        placeholder={t('e.g. empty grasp, bottle, cap', '例：empty grasp、bottle、cap（英語で検索）')} />
      <label htmlFor="mistake-action-stage">{t('Mistake label', '失敗動作ラベル')}</label>
      <select id="mistake-action-stage" value={selected.id} onChange={event => void choose(event.target.value)}>
        {visible.map(option => (
          <option key={option.id} value={option.id}>
            {option.mistake === 'false' ? t('Normal', '正常動作') : option.mistake}
          </option>
        ))}
      </select>
      <div className="mistake-selection">
        <p><strong>{t('Mistake', '失敗動作')}</strong> {selected.mistake}</p>
      </div>
      <p className="conditioning-status" role="status">
        {busy ? t('Saving…', '保存中…')
          : !status?.runtime ? t('Saved for the next 58-repo run.', '保存済み。次回の 58-repo モデル起動時に使用します。')
          : status.runtime.selected_id === selected.id && status.runtime.mode === 'policy'
            ? t('Applied. Stays selected until you change it.', '適用済み。設定を変更するまで保持されます。')
            : t('Saved. Applies on the next active inference.', '保存済み。次の推論から反映されます。')}
      </p>
      {error && <p className="conditioning-status error" role="alert">{errorText}</p>}
    </fieldset>
  )
}
