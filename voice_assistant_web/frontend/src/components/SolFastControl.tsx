import { useEffect, useRef, useState } from 'react'
import { apiBase } from '../services/api'

export function SolFastControl({ language }: { language: string }) {
  const [enabled, setEnabled] = useState<boolean | null>(null)
  const [saving, setSaving] = useState(false)
  const [writable, setWritable] = useState(true)
  const [error, setError] = useState('')
  const busy = useRef(false)
  const version = useRef(0)
  const alive = useRef(false)
  const note = language === 'ja' ? '次に Sol に送信するリクエストから有効になります' : language === 'zh' ? '从下一次GPT请求生效' : 'Applies to the next GPT request'
  useEffect(() => {
    alive.current = true
    const refresh = async () => {
      const current = version.current
      try {
        const response = await fetch(`${apiBase}/api/high-level/settings`, { cache: 'no-store', signal: AbortSignal.timeout(5000) })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (alive.current && !busy.current && current === version.current) { setEnabled(data.fast_enabled); setWritable(data.writable !== false); setError('') }
      } catch (err) { if (alive.current && !busy.current && current === version.current) setError(String(err)) }
    }
    void refresh()
    const timer = window.setInterval(() => { if (!busy.current) void refresh() }, 3000)
    return () => { alive.current = false; window.clearInterval(timer) }
  }, [])
  const toggle = async () => {
    if (!writable || enabled === null || busy.current) return
    busy.current = true; version.current++; setSaving(true); setError('')
    try {
      const response = await fetch(`${apiBase}/api/high-level/settings`, { method: 'PUT',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ fast_enabled: !enabled }), signal: AbortSignal.timeout(5000) })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`)
      if (alive.current) setEnabled(data.fast_enabled)
    } catch (err) { if (alive.current) setError(String(err)) }
    finally { busy.current = false; if (alive.current) setSaving(false) }
  }
  return <div className="sol-fast-control">
    <button type="button" role="switch" aria-label="Sol 6.2 Fast" aria-checked={enabled === true}
      className={`ghost-button ${enabled ? 'active' : ''}`} disabled={!writable || saving || enabled === null} onClick={() => { void toggle() }}>
      Sol Fast · {saving ? '…' : enabled === null ? '…' : enabled ? 'ON' : 'OFF'}
    </button>
    <small>{writable ? note : language === 'ja' ? '起動時の設定が適用されています' : language === 'zh' ? '启动时设定' : 'Set at launch'}</small>
    {error && <small className="error-text" role="alert">{language === 'ja' ? 'Sol の Fast 設定を処理できませんでした。 ' : ''}{error}</small>}
  </div>
}
