import { PilotIcon } from './components/PilotIcon'
import { useEffect, useRef, useState } from 'react'
import { apiBase } from './services/api'
import type { AppLanguage } from './i18n'

type State = { status: string; frames: number; path?: string; error?: string; paused: boolean;
  online?: boolean; mode?: string; command_id?: string; command_error?: string; batch_name?: string }
type Props = { open: boolean; onClose: () => void; language: AppLanguage }

const copy = {
  en: {
    title: 'Recording', close: 'Close recording',
    finishHint: 'Finishing the recording pauses the robot in place. Select Resume to continue.',
    collection: 'Data collection page', folder: 'Save location', existing: 'Existing folder',
    choose: 'Select a folder', unsupportedFolder: ' (Unavailable for recording)', refresh: 'Refresh',
    newFolder: 'New folder', example: 'e.g. 2026-10-19-rinse', create: 'Create and select',
    working: 'Working…', root: 'Storage root',
    files: 'Each episode saves four MP4 videos and an HDF5 file. Existing folders continue from the next episode number.',
    mode: { idle: 'Ready', recording: 'Recording', saving: 'Saving', saved: 'Saved', error: 'Error' },
    offline: 'Runtime offline', paused: 'Paused', frames: (count: number) => `${count} frames`,
    rating: 'Recording rating (optional)', ratingHint: 'Used as a data annotation only.',
    unrated: 'Unrated', failedBehavior: 'Failed behavior', notes: 'Notes',
    start: 'Start recording', stop: 'Finish and pause', resume: 'Resume',
    safety: 'Start a task before recording. In an emergency, use the physical emergency stop.',
    pending: 'Waiting for runtime acknowledgement…', savedFiles: 'Saved episode · MP4 × 4 and HDF5',
    output: 'Episode output path', folderError: 'Could not load or create the folder.',
    commandError: 'Recording command failed.',
    timeout: 'The runtime did not respond. Check the robot state before trying again. Use the physical emergency stop in an emergency.',
  },
  ja: {
    title: '録画', close: '録画画面を閉じる',
    finishHint: '録画を終了すると、ロボットはその場で一時停止します。「運転を再開」で続行できます。',
    collection: 'データ収集ページ', folder: '保存先', existing: '既存フォルダー',
    choose: 'フォルダーを選択', unsupportedFolder: '（録画先に指定できません）', refresh: '更新',
    newFolder: '新規フォルダー', example: '例：2026-10-19-rinse', create: '作成して選択',
    working: '処理中…', root: '保存先のルート',
    files: '各エピソードにつき、4 台分の MP4 動画と HDF5 ファイルを保存します。既存のフォルダーでは連番で追加します。',
    mode: { idle: '待機中', recording: '録画中', saving: '保存中', saved: '保存済み', error: 'エラー' },
    offline: 'ランタイムに未接続', paused: '一時停止中', frames: (count: number) => `${count} フレーム`,
    rating: '収集データの評価（任意）', ratingHint: '評価は収集データにのみ記録されます。',
    unrated: '評価なし', failedBehavior: '失敗動作を含む', notes: 'メモ',
    start: '録画を開始', stop: '録画終了・一時停止', resume: '運転を再開',
    safety: 'タスクを開始してから録画してください。緊急時は実機の非常停止ボタンを使用してください。',
    pending: 'ランタイムの応答待ち…', savedFiles: '保存済みエピソード · MP4 × 4 と HDF5',
    output: 'エピソードの出力先', folderError: 'フォルダーを読み込めないか、作成できませんでした。',
    commandError: '録画の操作を実行できませんでした。',
    timeout: 'ランタイムから応答がありません。ロボットの状態を確認してから再試行してください。緊急時は実機の非常停止ボタンを使用してください。',
  },
}

// No task or actuator command is sent when opening the drawer or starting a recording.
export function RecordingPanel({ open, onClose, language }: Props) {
  const t = copy[language]
  const dialog = useRef<HTMLDialogElement>(null)
  const [state, setState] = useState<State>({ status: 'idle', frames: 0, paused: false })
  const [rating, setRating] = useState<number | null>(null)
  const [isError, setIsError] = useState(false)
  const [note, setNote] = useState('')
  const [batchName, setBatchName] = useState(() => localStorage.getItem('aloha-recording-batch') ?? '')
  const [pending, setPending] = useState<{ id: string; since: number } | null>(null)
  const [error, setError] = useState('')
  const [folders, setFolders] = useState<{ name: string; recordable: boolean }[]>([])
  const [folderError, setFolderError] = useState('')
  const [folderBusy, setFolderBusy] = useState(false)
  const [newFolder, setNewFolder] = useState('')
  const [folderRoot, setFolderRoot] = useState('')

  const loadFolders = async (name?: string) => {
    setFolderBusy(true)
    setFolderError('')
    try {
      const response = await fetch(`${apiBase}/api/recording/folders`, name === undefined ? {} : {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail ?? `HTTP ${response.status}`)
      setFolders(result.folders)
      setFolderRoot(result.root)
      if (name !== undefined) {
        setBatchName(name)
        localStorage.setItem('aloha-recording-batch', name)
        setNewFolder('')
      }
    } catch (reason) {
      setFolderError(reason instanceof Error ? `${t.folderError} (${reason.message})` : t.folderError)
    } finally { setFolderBusy(false) }
  }

  useEffect(() => { if (open) void loadFolders() }, [open])

  useEffect(() => {
    const element = dialog.current
    if (open && !element?.open) element?.showModal()
    else if (!open && element?.open) element.close()
  }, [open])

  useEffect(() => {
    let active = true
    const refresh = async () => {
      try {
        const response = await fetch(`${apiBase}/api/recording`)
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const next: State = await response.json()
        if (active) setState(next)
      } catch {
        if (active) setState(previous => ({ ...previous, online: false }))
      }
    }
    void refresh()
    const timer = window.setInterval(() => void refresh(), 500)
    return () => { active = false; window.clearInterval(timer) }
  }, [])

  useEffect(() => {
    if (!pending) return
    if (state.command_id === pending.id) {
      setPending(null)
      setError(state.command_error ? `${t.commandError} (${state.command_error})` : '')
    } else if (Date.now() - pending.since > 5000) {
      setPending(null)
      setError(t.timeout)
    }
  }, [state, pending, t])

  const send = async (action: 'start' | 'stop' | 'resume') => {
    setError('')
    setPending({ id: 'sending', since: Date.now() })
    try {
      const response = await fetch(`${apiBase}/api/recording`, { method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, batch_name: batchName || null, annotations: { rating, is_error: isError, note } }) })
      if (!response.ok) {
        const detail = await response.json()
        throw new Error(detail.detail ?? `HTTP ${response.status}`)
      }
      const result = await response.json()
      if (action === 'start') localStorage.setItem('aloha-recording-batch', batchName)
      setPending({ id: result.command_id, since: Date.now() })
    } catch (reason) {
      setPending(null)
      setError(reason instanceof Error ? `${t.commandError} (${reason.message})` : t.commandError)
    }
  }

  const active = state.status === 'recording'
  return <dialog ref={dialog} id="pilot-recording" className="inference-settings-drawer recording-drawer" aria-labelledby="recording-title"
    onClose={onClose} onCancel={event => { event.preventDefault(); onClose() }}
    onClick={event => {
      if (event.target !== event.currentTarget) return
      const rect = event.currentTarget.getBoundingClientRect()
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) onClose()
    }}>
    <div className="motor-drawer-header">
      <div><h2 id="recording-title">{t.title}</h2></div>
      <button className="conditioning-close" type="button" aria-label={t.close} onClick={onClose} />
    </div>
    <p className="conditioning-description">{t.finishHint}</p>
    <div className="conditioning-body">
      <a href={`http://${window.location.hostname}:8765/`} target="_blank" rel="noopener noreferrer">{t.collection} ↗</a>
      <fieldset className="conditioning-fieldset" disabled={active || state.status === 'saving' || !!pending || folderBusy}>
        <legend>{t.folder}</legend>
        <div className="recording-folder-row">
        <label className="recording-note">{t.existing}
          <select value={folders.some(folder => folder.name === batchName) ? batchName : ''}
            onChange={event => { setBatchName(event.target.value); localStorage.setItem('aloha-recording-batch', event.target.value) }}>
            <option value="">{t.choose}</option>
            {folders.map(folder => <option key={folder.name} value={folder.name} disabled={!folder.recordable}>
              {folder.name}{folder.recordable ? '' : t.unsupportedFolder}
            </option>)}
          </select>
        </label>
        <button className="pilot-inline-button" type="button" onClick={() => void loadFolders()}><PilotIcon name="refresh" />{t.refresh}</button>
        </div>
        <div className="recording-folder-row">
        <label className="recording-note">{t.newFolder}
          <input value={newFolder} maxLength={96} placeholder={t.example}
            onChange={event => setNewFolder(event.target.value)} />
        </label>
        <button className="pilot-inline-button" type="button" disabled={!newFolder.trim()} onClick={() => void loadFolders(newFolder.trim())}><PilotIcon name="folder" />{t.create}</button>
        </div>
      </fieldset>
      {folderBusy && <p role="status">{t.working}</p>}
      {folderError && <p role="alert" className="conditioning-status error">{folderError}</p>}
      {folderRoot && <p className="conditioning-description">{t.root} · {folderRoot}</p>}
      <p className="conditioning-description">{t.files}</p>
      <div className="conditioning-active" aria-live="polite">
        <strong>{state.online ? t.mode[state.status as keyof typeof t.mode] ?? state.status : t.offline}{state.paused ? ` · ${t.paused}` : ''}</strong>
        <span>{t.frames(state.frames)}</span>
      </div>
      <fieldset className="conditioning-fieldset" disabled={state.status === 'saving' || !!pending}>
        <legend>{t.rating}</legend>
        <p className="conditioning-description">{t.ratingHint}</p>
        <div className="recording-scores">
          {[null, 0, 1, 2, 3, 4, 5].map(score => <label className="conditioning-option" key={score ?? 'none'}>
            <input className="conditioning-radio" type="radio" name="recording-rating"
              checked={rating === score} onChange={() => setRating(score)} />
            <span className="conditioning-score">{score ?? t.unrated}</span>
          </label>)}
        </div>
        <label className="recording-error-label"><input type="checkbox" checked={isError}
          onChange={event => setIsError(event.target.checked)} />{t.failedBehavior}</label>
        <label className="recording-note">{t.notes}<textarea value={note} maxLength={2000}
          onChange={event => setNote(event.target.value)} /></label>
      </fieldset>
      <div className="pilot-recording-actions">
      <button className="conditioning-save pilot-inline-button" type="button" disabled={folderBusy || !!folderError || !folders.some(folder => folder.name === batchName && folder.recordable) || !state.online || !!pending || active || state.status === 'saving' || state.paused || state.mode !== 'policy'}
        onClick={() => void send('start')}><PilotIcon name="record" />{t.start}</button>
      <button className="recording-stop pilot-inline-button" type="button" disabled={!state.online || !active}
        onClick={() => void send('stop')}><PilotIcon name="stop" />{t.stop}</button>
      <button className="ghost-button pilot-inline-button" type="button" disabled={!state.online || !!pending || !state.paused || state.status !== 'saved'}
        onClick={() => void send('resume')}><PilotIcon name="play" />{t.resume}</button>
      </div>
      <p className="conditioning-description">{t.safety}</p>
      {pending && <p role="status">{t.pending}</p>}
      {(error || state.error) && <p className="conditioning-status error" role="alert">{error || `${t.commandError} (${state.error})`}</p>}
      {state.path && <div className="recording-path"><strong>{state.status === 'saved' ? t.savedFiles : t.output}</strong><code>{state.path}</code></div>}
    </div>
  </dialog>
}
