import { MotorReads, type MotorReadHealth } from './MotorReads'
import { PilotIcon } from './components/PilotIcon'
import { PilotSettings } from './PilotSettings'
import { useEffect, useRef, useState } from 'react'
import { ActionDrawer } from './components/ActionDrawer'
import { InferenceMonitorDrawer, inferenceMonitorTitle } from './InferenceMonitorDrawer'
import { RecordingPanel } from './RecordingPanel'
import { RuntimeParametersDrawer } from './RuntimeParametersDrawer'
import { CameraGrid } from './components/CameraGrid'
import { MotorDrawer } from './components/MotorDrawer'
import { RobotViewer } from './components/RobotViewer'
import { VoicePanel } from './components/VoicePanel'
import { AppLanguage, runtimeModeLabel, translations } from './i18n'
import { apiBase, wsBase } from './services/api'

type RealtimeState = {
  robot: {
    timestamp: number | null
    mode: string
    task_mode?: string
    current_task: string | null
    inference_prompt: string | null
    operator: string | null
    camera_low_position: 'front' | 'rear' | null
    rating: number | null
    qpos: number[]
    effort: number[]
    joint_effort: Record<string, { names?: string[]; values?: number[] }>
    joint_temperature: Record<string, { names?: string[]; values?: number[] }>
    latest_action: number[]
  }
  camera_status: Record<string, boolean>
  camera_timestamps: Record<string, number | null>
  camera_jpeg_b64: Record<string, string>
}

const initialState: RealtimeState = {
  robot: {
    timestamp: null,
    mode: 'waiting',
    current_task: null,
    inference_prompt: null,
    operator: null,
    camera_low_position: null,
    rating: null,
    qpos: [],
    effort: [],
    joint_effort: {},
    joint_temperature: {},
    latest_action: [],
  },
  camera_status: {},
  camera_timestamps: {},
  camera_jpeg_b64: {},
}

const TASK_NUMBERS = ['1', '2', '3', '4', '5', '6'] as const

const runtimeCopy = {
  en: {
    connection: 'Connection', mode: 'Runtime mode', lastMode: 'Last runtime mode', dismiss: 'Dismiss alert',
    connectionAlert: { title: 'Runtime status unavailable', message: 'No recent updates from the robot runtime.' },
    feedbackAlert: { title: 'Waiting for joint feedback', message: 'New robot commands are paused while joint readings recover.' },
    motorAlert: { title: 'Motor feedback error', message: 'Open Tools → Read errors for the motor diagnostics.' },
  },
  ja: {
    connection: '接続', mode: '動作モード', lastMode: '最終動作モード', dismiss: '通知を閉じる',
    connectionAlert: { title: 'ロボットの状態を受信できません', message: 'ロボットからの状態更新が途切れています。' },
    feedbackAlert: { title: '関節状態の受信待ち', message: '関節状態を再取得するまで、新しい動作指令を保留します。' },
    motorAlert: { title: 'モーターの読み取りエラー', message: '「ツール」の「読み取りエラー」で詳細を確認できます。' },
  },
}
type RuntimeIssue = 'connectionAlert' | 'feedbackAlert' | 'motorAlert'
const CONNECTION_ALERT_AFTER_S = 3
const FEEDBACK_ALERT_AFTER_MS = 400

export default function App() {
  const [state, setState] = useState<RealtimeState>(initialState)
  const [language, setLanguage] = useState<AppLanguage>('en')
  const [dispatchError, setDispatchError] = useState('')
  const [cameraView, setCameraView] = useState<'focus' | 'quad'>('quad')
  const [settingsOpen, setSettingsOpen] = useState(false)
  useEffect(() => {
    if (settingsOpen) return
    let active = true
    let timer: number
    async function refresh() {
      try {
        const res = await fetch('/api/value-monitor/settings', {cache:'no-store', signal:AbortSignal.timeout(4000)})
        if (!res.ok) return
        const {layout} = await res.json()
        if (active && (layout === 'focus' || layout === 'quad')) setCameraView(layout)
      } catch { /* Keep the last acknowledged layout during reconnects. */ }
      finally { if (active) timer = window.setTimeout(refresh, 3000) }
    }
    void refresh()
    return () => { active = false; clearTimeout(timer) }
  }, [settingsOpen])
  const [toolsOpen, setToolsOpen] = useState(false)
  const toolsRoot = useRef<HTMLDivElement>(null)
  const toolsButton = useRef<HTMLButtonElement>(null)
  const [motorReadsOpen, setMotorReadsOpen] = useState(false)
  const [motorReadHealth, setMotorReadHealth] = useState<MotorReadHealth>({ count: null })
  const [motorDrawerOpen, setMotorDrawerOpen] = useState(false)
  const [actionDrawerOpen, setActionDrawerOpen] = useState(false)
  const [reviewLink] = useState(() => {
    const params = new URLSearchParams(window.location.search)
    return { open: params.get('inference') === 'recordings', rollout: params.get('rollout') }
  })
  const [conditioningDrawerOpen, setConditioningDrawerOpen] = useState(reviewLink.open)
  const [recordingDrawerOpen, setRecordingDrawerOpen] = useState(false)
  const [runtimeParametersOpen, setRuntimeParametersOpen] = useState(false)
  const t = translations[language]
  const statusText = runtimeCopy[language]
  useEffect(() => { document.documentElement.lang = language }, [language])
  const [openedAt] = useState(() => Date.now() / 1000)
  const [now, setNow] = useState(openedAt)
  const [alert, setAlert] = useState<RuntimeIssue | null>(null)

  useEffect(() => {
    let isActive = true
    let socket: WebSocket | null = null
    let reconnectTimer: number | null = null

    const connect = () => {
      const ws = new WebSocket(`${wsBase}/ws/realtime`)
      socket = ws

      ws.onmessage = (event) => {
        if (!isActive) return
        const update: RealtimeState = JSON.parse(event.data)
        setState({ ...update, robot: { ...initialState.robot, ...update.robot } })
      }

      ws.onclose = () => {
        if (!isActive) return
        reconnectTimer = window.setTimeout(connect, 1000)
      }

      ws.onerror = () => {
        ws.close()
      }
    }

    connect()

    return () => {
      isActive = false
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer)
      }
      socket?.close()
    }
  }, [])

  useEffect(() => {
    if (!toolsOpen) return
    const closeOutside = (event: PointerEvent) => {
      if (event.target instanceof Node && !toolsRoot.current?.contains(event.target)) setToolsOpen(false)
    }
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      setToolsOpen(false)
      toolsButton.current?.focus()
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('keydown', closeOnEscape)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('keydown', closeOnEscape)
    }
  }, [toolsOpen])

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 250)
    return () => window.clearInterval(timer)
  }, [])

  const age = state.robot.timestamp === null ? null : Math.max(0, now - state.robot.timestamp)
  const isLive = age !== null && age < 1
  const freshnessLabel = age === null ? t.waitingForRobot : isLive ? t.live : t.stale(age.toFixed(1))
  const connectionLost = age === null ? now - openedAt >= CONNECTION_ALERT_AFTER_S : age >= CONNECTION_ALERT_AFTER_S
  const issue: RuntimeIssue | null = connectionLost ? 'connectionAlert'
    : isLive && state.robot.mode === 'waiting_for_feedback' ? 'feedbackAlert'
    : isLive && motorReadHealth.severity === 'error' ? 'motorAlert' : null
  useEffect(() => {
    setAlert(null)
    if (!issue) return
    const timer = window.setTimeout(() => setAlert(issue), issue === 'connectionAlert' ? 0 : FEEDBACK_ALERT_AFTER_MS)
    return () => window.clearTimeout(timer)
  }, [issue])
  const visibleAlert = alert && alert === issue ? statusText[alert] : null

  const dispatchTask = async (taskNumber: string) => {
    setDispatchError('')
    try {
      const response = await fetch(`${apiBase}/api/tasks/${taskNumber}`, { method: 'POST' })
      if (response.status === 503) {
        setDispatchError(language === 'ja' ? 'ロボットに接続されていません。タスクは開始されていません。' : 'Robot runtime is offline. No task was started.')
        return
      }
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }
    } catch {
      setDispatchError(t.dispatchFailed)
    }
  }

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (settingsOpen || toolsOpen || motorDrawerOpen || actionDrawerOpen || motorReadsOpen
        || conditioningDrawerOpen || recordingDrawerOpen || runtimeParametersOpen) return
      if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return
      const active = document.activeElement
      if (
        active instanceof HTMLInputElement ||
        active instanceof HTMLTextAreaElement ||
        active instanceof HTMLSelectElement ||
        active?.getAttribute('contenteditable') === 'true'
      ) {
        return
      }
      // Hidden exp_insert shortcuts; keep the existing page and numeric controls unchanged.
      if (state.robot.task_mode === 'exp_insert') {
        const bottle = { a: '1', b: '2', c: '3' }[event.key.toLowerCase()]
        if (bottle) {
          event.preventDefault()
          void dispatchTask(`bottle_${bottle}`)
          return
        }
      }
      if (event.shiftKey) return
      if (TASK_NUMBERS.includes(event.key as (typeof TASK_NUMBERS)[number])) {
        void dispatchTask(event.key)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [language, t.dispatchFailed, conditioningDrawerOpen, recordingDrawerOpen, runtimeParametersOpen, motorDrawerOpen, actionDrawerOpen, motorReadsOpen, toolsOpen, settingsOpen, state.robot.task_mode])

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1 className="header-brand">
          <img src="/eii-logo.svg" alt={t.title} width={222} height={50} />
        </h1>
        <nav className="pilot-header-actions" aria-label={language === 'ja' ? '操作パネル' : 'Control panels'}>
          <button className="ghost-button pilot-header-button" type="button" aria-haspopup="dialog"
            aria-controls="inference-monitor" aria-expanded={conditioningDrawerOpen}
            title={inferenceMonitorTitle(language)} onClick={() => setConditioningDrawerOpen(true)}>
            <PilotIcon name="inference" /><span>{inferenceMonitorTitle(language)}</span>
          </button>
          <button className="ghost-button pilot-header-button" type="button" aria-haspopup="dialog" aria-expanded={recordingDrawerOpen}
            aria-controls="pilot-recording" title={language === 'ja' ? '録画' : 'Recording'}
            onClick={() => setRecordingDrawerOpen(true)}>
            <PilotIcon name="record" /><span>{language === 'ja' ? '録画' : 'Recording'}</span>
          </button>
          <div className="pilot-tools" ref={toolsRoot} onBlur={event => {
            if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setToolsOpen(false)
          }}>
            <button className="ghost-button pilot-header-button pilot-tools-toggle" type="button" ref={toolsButton}
              aria-expanded={toolsOpen} aria-controls="pilot-tools" onClick={() => setToolsOpen(open => !open)}>
              <PilotIcon name="tools" /><span>{language === 'ja' ? 'ツール' : 'Tools'}</span>
              <PilotIcon name="chevron" />
            </button>
            <div className="pilot-tool-popover" id="pilot-tools" hidden={!toolsOpen}>
              <dl className="pilot-runtime-status">
                <div><dt>{statusText.connection}</dt><dd data-live={isLive}>{freshnessLabel}</dd></div>
                <div><dt>{isLive ? statusText.mode : statusText.lastMode}</dt>
                  <dd>{age === null ? '—' : runtimeModeLabel(state.robot.mode, language)}</dd></div>
              </dl>
              <div className="pilot-tool-list">
                <button type="button" aria-haspopup="dialog" aria-controls="pilot-settings"
                  onClick={() => { setToolsOpen(false); setSettingsOpen(true) }}>
                  <PilotIcon name="tools" /><span>{language === 'ja' ? '設定' : 'Settings'}</span>
                </button>
                <button type="button" onClick={() => { setToolsOpen(false); setMotorDrawerOpen(true) }}>
                  <PilotIcon name="motors" /><span>{language === 'ja' ? 'モーター' : 'Motors'}</span>
                </button>
                <button type="button" onClick={() => { setToolsOpen(false); setActionDrawerOpen(true) }}>
                  <PilotIcon name="actions" /><span>{language === 'ja' ? '動作指令' : 'Actions'}</span>
                </button>
                <button type="button" aria-haspopup="dialog" aria-controls="motor-read-diagnostics"
                  onClick={() => { setToolsOpen(false); setMotorReadsOpen(true) }}>
                  <PilotIcon name="warning" /><span>{language === 'ja' ? '読み取りエラー' : 'Read errors'}</span>
                  <strong className="reads-count" data-severity={motorReadHealth.severity}>{motorReadHealth.count ?? '—'}</strong>
                </button>
                <button type="button" aria-haspopup="dialog" aria-controls="runtime-parameters"
                  onClick={() => { setToolsOpen(false); setRuntimeParametersOpen(true) }}>
                  <PilotIcon name="parameters" /><span>{language === 'ja' ? '起動設定' : 'Parameters'}</span>
                </button>
              </div>
              <label className="pilot-tool-language">
                <span>{t.language}</span>
                <select value={language} onChange={event => setLanguage(event.target.value as AppLanguage)}>
                  <option value="en">{t.english}</option>
                  <option value="ja">{t.japanese}</option>
                </select>
              </label>
            </div>
          </div>
        </nav>
      </header>

      {visibleAlert && <aside className="pilot-runtime-alert" aria-label={visibleAlert.title}>
        <PilotIcon name="warning" />
        <div role="alert"><strong>{visibleAlert.title}</strong><p>{visibleAlert.message}</p></div>
        <button type="button" className="conditioning-close" aria-label={statusText.dismiss}
          onClick={() => setAlert(null)} />
      </aside>}

      <main className="layout">
        <CameraGrid
          cameraStatus={state.camera_status}
          cameraTimestamps={state.camera_timestamps}
          cameraFrames={state.camera_jpeg_b64}
          language={language}
          currentTask={state.robot.current_task}
          cameraView={cameraView}
        />
        <aside className="control-rail">
          <RobotViewer
            latestAction={state.robot.latest_action.length ? state.robot.latest_action : null}
            qpos={state.robot.qpos.length ? state.robot.qpos : null}
            language={language}
          />
          <VoicePanel
            taskMode={state.robot.task_mode}
            inferencePrompt={state.robot.inference_prompt}
            language={language}
            dispatchTask={dispatchTask}
            dispatchError={dispatchError}
          />

        </aside>
      </main>
      {settingsOpen && <PilotSettings language={language} cameraView={cameraView}
        changeView={setCameraView}
        close={() => { setSettingsOpen(false); toolsButton.current?.focus() }} />}
      <RuntimeParametersDrawer language={language} open={runtimeParametersOpen} onClose={() => { setRuntimeParametersOpen(false); toolsButton.current?.focus() }} />
      <InferenceMonitorDrawer language={language} inferencePrompt={state.robot.inference_prompt} runtimeMode={state.robot.mode}
        initialRecordings={reviewLink.open} initialRollout={reviewLink.rollout}
        open={conditioningDrawerOpen} onClose={() => {
          setConditioningDrawerOpen(false)
          const url = new URL(window.location.href)
          if (url.searchParams.get('inference') === 'recordings') {
            url.searchParams.delete('inference')
            url.searchParams.delete('rollout')
            window.history.replaceState(window.history.state, '', url)
          }
        }}
        operator={state.robot.operator ?? null} rating={state.robot.rating ?? null}
        camera_low_position={state.robot.camera_low_position ?? null} />
      <MotorReads language={language} open={motorReadsOpen} onClose={() => { setMotorReadsOpen(false); toolsButton.current?.focus() }} onHealth={setMotorReadHealth} />
      <RecordingPanel language={language} open={recordingDrawerOpen} onClose={() => setRecordingDrawerOpen(false)} />
      <MotorDrawer
        language={language}
        open={motorDrawerOpen}
        onClose={() => { setMotorDrawerOpen(false); toolsButton.current?.focus() }}
        jointEffort={state.robot.joint_effort}
        jointTemperature={state.robot.joint_temperature}
      />
      <ActionDrawer
        language={language}
        open={actionDrawerOpen}
        onClose={() => { setActionDrawerOpen(false); toolsButton.current?.focus() }}
        latestAction={state.robot.latest_action}
      />
    </div>
  )
}
