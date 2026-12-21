import { useEffect, useRef, useState } from 'react'
import { apiBase } from './services/api'

type Parameters = Record<string, unknown>
type Snapshot = {
  captured_at: string
  runtime_started_at: string | null
  server_started_at: string | null
  runtime: Parameters
  policy_server: Parameters
  checkpoint: Parameters
  sol: Parameters
  runtime_environment: Parameters
  code?: Parameters
}
type SolStatus = {
  checkpoint_step?: string | number
  request_interval_seconds?: number
  request_schedule?: string
  prompt_contract?: { reply_expiry?: number | null }
}

const japaneseParameterLabels: Record<string, string> = {
  config_name: '学習設定名',
  checkpoint_step: 'チェックポイントのステップ',
  source_checkpoint_step: '元のチェックポイントのステップ',
  camera_keys: '入力カメラ',
  image_resolution: '入力画像の解像度',
  num_frames: '入力フレーム数',
  stride_seconds: 'フレーム間隔（秒）',
  mosaic: 'モザイク入力',
  adapt_to_pi: 'π 用の入力変換',
  action_horizon: '予測する動作ステップ数',
  action_dim: '動作の次元数',
  joint_position_history: '関節位置の履歴',
  camera_high_source: '上部カメラの映像ソース',
  training_time_rtc: '学習時の RTC',
  enabled: '有効',
  request_interval_seconds: 'リクエスト間隔（秒）',
  reply_expiry_seconds: '応答の有効期限（秒）',
  request_schedule: 'リクエストの送信方法',
  status: '状態',
  container: 'コンテナー',
  command: '起動コマンド',
  host: 'ホスト',
  port: 'ポート',
  training_commit: '学習時のコミット',
}

function valueText(value: unknown) {
  if (value == null) return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

export function RuntimeParametersDrawer({ open, onClose, language }: {
  open: boolean
  onClose: () => void
  language: string
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [liveSol, setLiveSol] = useState<SolStatus | null>(null)
  const [error, setError] = useState(false)
  const ja = language === 'ja'
  const title = ja ? '起動設定' : 'Parameters'

  useEffect(() => {
    const element = dialog.current
    if (open && !element?.open) element?.showModal()
    else if (!open && element?.open) element.close()
  }, [open])

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    setSnapshot(null)
    setLiveSol(null)
    setError(false)
    const read = async (url: string) => {
      const response = await fetch(url, { signal: controller.signal, cache: 'no-store' })
      if (!response.ok || !response.headers.get('content-type')?.includes('application/json'))
        throw new Error(`Snapshot or status unavailable (HTTP ${response.status})`)
      return response.json()
    }
    let timer: number | undefined
    const refresh = async () => {
      try {
        const [startup, status] = await Promise.allSettled([
          read(`${import.meta.env.BASE_URL}runtime-state/startup.json`),
          read(`${apiBase}/api/high-level/status`),
        ])
        if (controller.signal.aborted) return
        setSnapshot(startup.status === 'fulfilled' ? startup.value : null)
        setError(startup.status === 'rejected')
        setLiveSol(status.status === 'fulfilled' ? status.value : null)
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 5000)
      }
    }
    void refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [open])

  const matching = snapshot && liveSol?.checkpoint_step != null &&
    String(snapshot.checkpoint.checkpoint_step) === String(liveSol.checkpoint_step)
  const stale = snapshot && liveSol?.checkpoint_step != null && !matching
  const sol = snapshot && {
    ...snapshot.sol,
    ...(matching && snapshot.sol.enabled !== false ? {
      request_interval_seconds: liveSol?.request_interval_seconds ?? snapshot.sol.request_interval_seconds,
      reply_expiry_seconds: liveSol?.prompt_contract?.reply_expiry === undefined
        ? snapshot.sol.reply_expiry_seconds : liveSol.prompt_contract.reply_expiry,
      request_schedule: liveSol?.request_schedule ?? snapshot.sol.request_schedule,
    } : {}),
  }
  const sections: [string, Parameters][] = snapshot && sol ? [
    [ja ? 'モデルと入力カメラ' : 'Checkpoint and cameras', snapshot.checkpoint],
    ['Sol', sol],
    [ja ? 'ランタイム' : 'Runtime', snapshot.runtime],
    [ja ? '推論サーバー' : 'Policy server', snapshot.policy_server],
    [ja ? '実行時の環境変数' : 'Runtime environment', snapshot.runtime_environment],
    ...(snapshot.code ? [[ja ? 'コード' : 'Code checkouts', snapshot.code] as [string, Parameters]] : []),
  ] : []

  const launchTime = (iso: string) => new Intl.DateTimeFormat(ja ? 'ja-JP' : 'en-GB', {
    dateStyle: 'medium', timeStyle: 'medium', timeZone: 'Asia/Tokyo',
  }).format(new Date(iso))

  return (
    <dialog ref={dialog} id="runtime-parameters" className="inference-settings-drawer runtime-parameters-drawer"
      aria-labelledby="runtime-parameters-title" onClose={onClose}
      onCancel={event => { event.preventDefault(); onClose() }}
      onClick={event => {
        if (event.target !== event.currentTarget) return
        const bounds = event.currentTarget.getBoundingClientRect()
        if (event.clientX < bounds.left || event.clientX > bounds.right ||
          event.clientY < bounds.top || event.clientY > bounds.bottom) onClose()
      }}>
      <div className="motor-drawer-header">
        <h2 id="runtime-parameters-title">{title}</h2>
        <button className="conditioning-close" type="button" aria-label={ja ? '閉じる' : 'Close runtime parameters'}
          onClick={onClose} />
      </div>
      {error && <p role="alert">{ja ? '起動時の設定を読み込めませんでした。' : 'No runtime startup snapshot available.'}</p>}
      {!snapshot && !error && <p role="status">{ja ? '読み込み中…' : 'Loading…'}</p>}
      {snapshot && <>
        <div className="runtime-parameters-meta">
          <p>{ja ? 'ランタイム起動時刻' : 'Runtime started'} · {snapshot.runtime_started_at ? launchTime(snapshot.runtime_started_at) + ' JST' : (ja ? '未起動' : 'Not started')}</p>
          {snapshot.server_started_at && <p>{ja ? '推論サーバー起動時刻' : 'Policy server started'} · {launchTime(snapshot.server_started_at)} JST</p>}
          <p>{ja ? '取得時刻' : 'Captured'} · {launchTime(snapshot.captured_at)} JST</p>
        </div>
        {stale && <p role="alert">{ja ? '現在のチェックポイントと起動時の記録が異なります。' : 'The live checkpoint differs from this startup snapshot.'}</p>}
        {sections.map(([heading, values]) => (
          <section className="runtime-parameters-section" key={heading}>
            <h3>{heading}</h3>
            <dl>
              {Object.entries(values).map(([key, value]) => (
                <div key={key}>
                  <dt title={ja ? key : undefined}>{ja ? japaneseParameterLabels[key] ?? key : key}</dt>
                  <dd>{ja && typeof value === 'boolean' ? value ? 'はい' : 'いいえ' : valueText(value)}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </>}
    </dialog>
  )
}
