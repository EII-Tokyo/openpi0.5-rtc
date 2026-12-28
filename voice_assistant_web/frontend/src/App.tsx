import { MotorReads, type MotorReadHealth } from './MotorReads'
import { PilotIcon } from './components/PilotIcon'
import { PilotSettings } from './PilotSettings'
import { useEffect, useRef, useState } from 'react'
import { ActionDrawer } from './components/ActionDrawer'
import { ValueMonitorDrawer, valueTitle, type ValueView } from './ValueMonitorDrawer'
import { InferenceMonitorDrawer, inferenceMonitorTitle } from './InferenceMonitorDrawer'
import { RuntimeParametersDrawer } from './RuntimeParametersDrawer'
import { CameraGrid } from './components/CameraGrid'
import { MotorDrawer } from './components/MotorDrawer'
import { RobotViewer } from './components/RobotViewer'
import { VoicePanel } from './components/VoicePanel'
import { AppLanguage, canDispatchTask, runtimeModeLabel, translations } from './i18n'
import { apiBase, wsBase } from './services/api'

type RealtimeState = {
  robot: {
    timestamp: number | null
    mode: string
    controller_status?: 'live' | 'offline' | 'stale'
    follower_only?: boolean | null
    task_mode?: string
    rinse_available?: boolean
    teleop_available?: boolean
    sleep_keeps_runtime?: boolean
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
    motorAlert: { title: 'Motor feedback error', message: 'Open Read errors for the motor diagnostics.' },
  },
  ja: {
    connection: '接続', mode: '動作モード', lastMode: '最終動作モード', dismiss: '通知を閉じる',
    connectionAlert: { title: 'ロボットの状態を受信できません', message: 'ロボットからの状態更新が途切れています。' },
    feedbackAlert: { title: '関節状態の受信待ち', message: '関節状態を再取得するまで、新しい動作指令を保留します。' },
    motorAlert: { title: 'モーターの読み取りエラー', message: '「読み取りエラー」で詳細を確認できます。' },
  },
}
type RuntimeIssue = 'connectionAlert' | 'feedbackAlert' | 'motorAlert'
const CONNECTION_ALERT_AFTER_S = 3
const FEEDBACK_ALERT_AFTER_MS = 400

export default function App() {
  const [state, setState] = useState<RealtimeState>(initialState)
  const [language, setLanguage] = useState<AppLanguage>(() => localStorage.getItem('pilot-language') === 'ja' ? 'ja' : 'en')
  const [dispatchError, setDispatchError] = useState('')
  const [cameraView, setCameraView] = useState<'focus' | 'quad'>('quad')
  const [layoutOnline, setLayoutOnline] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  useEffect(() => {
    if (settingsOpen) return
    let active = true
    let timer: number
    async function refresh() {
      try {
        const res = await fetch('/api/value-monitor/settings', {cache:'no-store', signal:AbortSignal.timeout(4000)})
        if (!res.ok) throw Error()
        const {layout} = await res.json()
        if (active && (layout === 'focus' || layout === 'quad')) { setCameraView(layout); setLayoutOnline(true) }
      } catch { if (active) setLayoutOnline(false) }
      finally { if (active) timer = window.setTimeout(refresh, layoutOnline ? 3000 : 20000) }
    }
    void refresh()
    return () => { active = false; clearTimeout(timer) }
  }, [settingsOpen, layoutOnline])
  const lastTrigger = useRef<HTMLButtonElement | null>(null)
  const [localView, setLocalView] = useState<'focus' | 'quad' | null>(null)
  const [compact, setCompact] = useState(() => localStorage.getItem('pilot-compact') === 'true')
  const restoreFocus = () => lastTrigger.current?.focus()
  const ja = language === 'ja'
  const [motorReadsOpen, setMotorReadsOpen] = useState(false)
  const [motorReadHealth, setMotorReadHealth] = useState<MotorReadHealth>({ count: null })
  const [motorDrawerOpen, setMotorDrawerOpen] = useState(false)
  const [actionDrawerOpen, setActionDrawerOpen] = useState(false)
  const [valuePanel, setValuePanel] = useState<{view: ValueView; rollout: string | null} | null>(() => {
    const params = new URLSearchParams(window.location.search)
    const view = params.get('value')
    if (view === 'recordings' || params.get('inference') === 'recordings')
      return { view: 'recordings', rollout: params.get('rollout') }
    if (view === 'live' || view === 'frames') return { view: view === 'live' ? 'value' : view, rollout: null }
    return null
  })
  const [tabRequest, setTabRequest] = useState<'results' | 'conditions' | 'prompt'>('results')
  const [conditioningDrawerOpen, setConditioningDrawerOpen] = useState(false)
  const [runtimeParametersOpen, setRuntimeParametersOpen] = useState(false)
  const t = translations[language]
  const statusText = runtimeCopy[language]
  useEffect(() => {
    if (!motorDrawerOpen && !actionDrawerOpen) return
    const background = document.querySelectorAll<HTMLElement>('.station-head, .station-nav, #live-view')
    background.forEach(node => { node.inert = true })
    document.querySelector<HTMLButtonElement>('.motor-drawer.open .motor-drawer-header button')?.focus()
    const cancel = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      setMotorDrawerOpen(false)
      setActionDrawerOpen(false)
    }
    window.addEventListener('keydown', cancel)
    return () => {
      window.removeEventListener('keydown', cancel)
      background.forEach(node => { node.inert = false })
      lastTrigger.current?.focus()
    }
  }, [motorDrawerOpen, actionDrawerOpen])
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
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 250)
    return () => window.clearInterval(timer)
  }, [])

  const age = state.robot.timestamp === null ? null : Math.max(0, now - state.robot.timestamp)
  const hasReport = age !== null && state.robot.controller_status !== 'offline'
  const isLive = hasReport && age < 1 && state.robot.controller_status !== 'stale'
  const freshnessLabel = !hasReport ? t.waitingForRobot : isLive ? t.live : state.robot.controller_status === 'stale' ? t.offline : t.stale(age.toFixed(1))
  const connectionLost = !hasReport ? now - openedAt >= CONNECTION_ALERT_AFTER_S
    : state.robot.controller_status === 'stale' || age >= CONNECTION_ALERT_AFTER_S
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

  // Both policies use command 1. A stale mode cannot identify its meaning.
  const taskMode = isLive ? state.robot.task_mode : undefined
  const rinseAvailable = taskMode === 'legacy' && state.robot.rinse_available === true
  const dispatchTask = async (taskNumber: string) => {
    if (!hasReport || ((!isLive || state.robot.mode === 'waiting_for_feedback') && !['3', '4', '5'].includes(taskNumber))) return
    if (!canDispatchTask(state.robot.mode, taskNumber)) return
    if (taskNumber === '1' && taskMode !== 'legacy' && taskMode !== 'insert_only') return
    if (taskNumber === '2' && !rinseAvailable) return
    if (taskNumber.startsWith('bottle_') && taskMode !== 'exp_insert') return
    setDispatchError('')
    try {
      const response = await fetch(`${apiBase}/api/tasks/${taskNumber}`, { method: 'POST' })
      if (taskNumber === '6' && response.status === 409) {
        setDispatchError(language === 'ja' ? 'リーダーアームが有効なコントローラーが必要です。' : 'Teleoperation unavailable. Enable leader arms in the robot runtime.')
        return
      }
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
      if (document.querySelector('dialog[open]') || settingsOpen || motorDrawerOpen || actionDrawerOpen || motorReadsOpen
        || conditioningDrawerOpen || valuePanel || runtimeParametersOpen) return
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
      if (taskMode === 'exp_insert') {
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
  }, [language, t.dispatchFailed, conditioningDrawerOpen, valuePanel, runtimeParametersOpen, motorDrawerOpen, actionDrawerOpen, motorReadsOpen, settingsOpen, taskMode, rinseAvailable, isLive, hasReport, state.robot.mode])

  function openMonitor(view: typeof tabRequest) {
    setTabRequest(view)
    setConditioningDrawerOpen(true)
  }
  const nav = (icon: React.ComponentProps<typeof PilotIcon>['name'], label: string, launch: () => void, selected: boolean, extra?: React.ReactNode) =>
    <button type="button" className="station-link" title={label} aria-label={label} aria-expanded={selected}
      aria-haspopup="dialog" onClick={event => { lastTrigger.current = event.currentTarget; launch() }}>
      <PilotIcon name={icon}/><span>{label}</span>{extra}
    </button>
  return (
    <div className="app-shell studio103" data-compact={compact}>
      <header className="station-head">
        <button type="button" className="station-icon collapse-rail" aria-expanded={!compact}
          aria-label={ja ? 'ナビゲーションの表示切替' : 'Toggle navigation labels'}
          onClick={() => { localStorage.setItem('pilot-compact', String(!compact)); setCompact(!compact) }}>
          <PilotIcon name="sidebar"/>
        </button>
        <h1><img src="/eii-logo.svg" alt="EII" width="84" height="20"/>Pilot</h1>
        <span className="station-id">ALOHA <b>103</b></span>
        <div className="station-state" title={isLive ? statusText.mode : statusText.lastMode}>
          <span data-live={isLive}>{freshnessLabel}</span>
          {hasReport && <strong>{!isLive && (ja ? '前回 · ' : 'Last · ')}{runtimeModeLabel(state.robot.mode,language)}</strong>}
        </div>
        <label className="station-lang"><PilotIcon name="globe"/>
          <select value={language} aria-label={t.language} onChange={event => {
            setLanguage(event.target.value as AppLanguage); localStorage.setItem('pilot-language',event.target.value)
          }}>
            <option value="en">{t.english}</option><option value="ja">{t.japanese}</option>
          </select>
        </label>
      </header>
      <nav className="station-nav" aria-label={ja ? '操作パネル' : 'Control panels'}>
        <a className="station-link station-current" href="#live-view" aria-current="page" title={ja ? 'ライブ' : 'Live view'}>
          <PilotIcon name="camera"/><span>{ja ? 'ライブ' : 'Live view'}</span></a>
        {nav('inference', inferenceMonitorTitle(language), () => openMonitor('results'), conditioningDrawerOpen)}
        {nav('value', valueTitle(language), () => setValuePanel({ view: 'value', rollout: null }), !!valuePanel)}
        <hr/>
        {nav('motors',ja ? 'モーター' : 'Motors', () => setMotorDrawerOpen(true),motorDrawerOpen)}
        {nav('actions',ja ? '動作指令' : 'Actions', () => setActionDrawerOpen(true), actionDrawerOpen)}
        {nav('warning',ja ? '読み取りエラー' : 'Read errors', () => setMotorReadsOpen(true), motorReadsOpen,
          !!motorReadHealth.count && <b className="reads-count" data-severity={motorReadHealth.severity}>{motorReadHealth.count}</b>)}
        {nav('parameters',ja ? '起動設定' : 'Parameters', () => setRuntimeParametersOpen(true), runtimeParametersOpen)}
        {nav('tools',ja ? '設定' : 'Settings', () => setSettingsOpen(true), settingsOpen)}
      </nav>

      {visibleAlert && <aside className="pilot-runtime-alert" aria-label={visibleAlert.title}>
        <PilotIcon name="warning" />
        <div role="alert"><strong>{visibleAlert.title}</strong><p>{visibleAlert.message}</p></div>
        <button type="button" className="conditioning-close" aria-label={statusText.dismiss}
          onClick={() => setAlert(null)} />
      </aside>}

      <main id="live-view" className="layout">
        <CameraGrid
          cameraFrames={state.camera_jpeg_b64}
          language={language}
          cameraView={localView ?? cameraView}
          changeLayout={setLocalView} localOverride={localView !== null} layoutOnline={layoutOnline}
        />
        <aside className="control-rail">
          <RobotViewer
            latestAction={state.robot.latest_action.length ? state.robot.latest_action : null}
            qpos={state.robot.qpos.length ? state.robot.qpos : null}
            language={language}
          />
          <VoicePanel
            taskMode={taskMode}
            rinseAvailable={rinseAvailable}
            sleepKeepsRuntime={!hasReport ? undefined : state.robot.sleep_keeps_runtime === true}
            teleopAvailable={state.robot.teleop_available === true}
            runtimeMode={state.robot.mode}
            inferencePrompt={state.robot.inference_prompt}
            language={language}
            dispatchTask={dispatchTask}
            dispatchError={dispatchError}
            live={isLive}
            hasReport={hasReport}
            followerOnly={state.robot.follower_only === true}
            currentTask={state.robot.current_task}
            openMonitor={(view, button) => { lastTrigger.current = button; openMonitor(view) }}
          />

        </aside>
      </main>
      {settingsOpen && <PilotSettings language={language} cameraView={cameraView}
        changeView={setCameraView} savedLayout={() => setLocalView(null)}
        close={() => { setSettingsOpen(false); restoreFocus() }} />}
      <RuntimeParametersDrawer language={language} open={runtimeParametersOpen} onClose={() => { setRuntimeParametersOpen(false); restoreFocus() }} />
      <InferenceMonitorDrawer language={language} inferencePrompt={state.robot.inference_prompt} runtimeMode={state.robot.mode}
        live={isLive} hasReport={hasReport} currentTask={state.robot.current_task} requestedView={tabRequest}
        open={conditioningDrawerOpen} onClose={() => { setConditioningDrawerOpen(false); restoreFocus() }}
        operator={state.robot.operator ?? null} rating={state.robot.rating ?? null}
        camera_low_position={state.robot.camera_low_position ?? null} />
      {valuePanel && <ValueMonitorDrawer open language={language} requestedView={valuePanel.view}
        initialRollout={valuePanel.rollout} onClose={() => {
          setValuePanel(null)
          const url = new URL(window.location.href)
          if (url.searchParams.get('inference') === 'recordings' || ['live','recordings','frames'].includes(url.searchParams.get('value') ?? '')) {
            if (url.searchParams.get('inference') === 'recordings') url.searchParams.delete('inference')
            url.searchParams.delete('value')
            if (valuePanel.view === 'recordings') url.searchParams.delete('rollout')
            window.history.replaceState(window.history.state, '', url)
          }
          requestAnimationFrame(restoreFocus)
        }} />}
      <MotorReads language={language} open={motorReadsOpen} onClose={() => { setMotorReadsOpen(false); restoreFocus() }} onHealth={setMotorReadHealth} />
      <MotorDrawer
        language={language}
        open={motorDrawerOpen}
        onClose={() => { setMotorDrawerOpen(false); restoreFocus() }}
        jointEffort={state.robot.joint_effort}
        jointTemperature={state.robot.joint_temperature}
      />
      <ActionDrawer
        language={language}
        open={actionDrawerOpen}
        onClose={() => { setActionDrawerOpen(false); restoreFocus() }}
        latestAction={state.robot.latest_action}
      />
    </div>
  )
}
