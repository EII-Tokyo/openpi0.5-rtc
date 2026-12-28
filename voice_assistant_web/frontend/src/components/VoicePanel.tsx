import { BottleTaskIcon } from './BottleTaskIcon'
import { StartPose } from './StartPose'
import { useActiveCheckpoint } from '../ActiveCheckpoint'
import { ControlsGuide } from './ControlsGuide'
import './controls.css'
import { useEffect, useMemo, useRef, useState } from 'react'
import { PilotIcon } from './PilotIcon'
import { AppLanguage, canDispatchTask, runtimeModeLabel, translations } from '../i18n'
import { apiBase } from '../services/api'

type Props = {
  taskMode?: string
  rinseAvailable: boolean
  sleepKeepsRuntime?: boolean
  teleopAvailable: boolean
  runtimeMode: string
  inferencePrompt: string | null
  language: AppLanguage
  dispatchTask: (taskNumber: string) => Promise<void>
  live: boolean
  hasReport: boolean
  followerOnly: boolean
  currentTask: string | null
  openMonitor: (view: 'results' | 'conditions' | 'prompt', button: HTMLButtonElement) => void
  dispatchError: string
}

const TASK_ICONS = { 1: 'cap', 2: 'rinse', 3: 'hand', 4: 'home', 5: 'moon', 6: 'pair' } as const
type Task = `${keyof typeof TASK_ICONS}` | 'insert'

const extensionForAudioType = (mimeType: string) => {
  const normalized = mimeType.split(';', 1)[0].trim().toLowerCase()
  if (normalized === 'audio/mp4') return 'm4a'
  if (normalized === 'audio/ogg') return 'ogg'
  if (normalized === 'audio/wav') return 'wav'
  if (normalized === 'audio/mpeg') return 'mp3'
  return 'webm'
}

export function VoicePanel({
  taskMode,
  rinseAvailable,
  sleepKeepsRuntime,
  teleopAvailable,
  runtimeMode,
  inferencePrompt,
  language,
  dispatchTask,
  dispatchError,
  openMonitor,
  live,
  hasReport,
  followerOnly,
  currentTask,
}: Props) {
  const t = translations[language]
  const checkpoint = useActiveCheckpoint()
  const ja = language === 'ja'
  const say = (en: string, jp: string) => (ja ? jp : en)
  const [voiceResult, setVoiceResult] = useState<string | null>(null)
  const [voiceDetails, setVoiceDetails] = useState(false)
  const teleopHints: Record<string, string> = {
    leader_follower_prepare: language === 'ja' ? '初期位置に移動中' : 'Moving to starting position',
    waiting_for_feedback: language === 'ja' ? '関節データの受信待ち' : 'Waiting for joint feedback',
    leader_follower_align:
      language === 'ja'
        ? '一時停止中 · リーダーを停止前の姿勢に戻してください'
        : 'Paused · align leaders with the held pose',
    leader_follower_reopen:
      language === 'ja' ? '両方のリーダーグリッパーを開いてください' : 'Open both leader grippers first',
    leader_follower_ready:
      language === 'ja'
        ? '開始するには片方のリーダーグリッパーを閉じてください'
        : 'Close either leader gripper to begin',
    leader_follower: language === 'ja' ? '遠隔操作中' : 'Following leader arms',
  }
  const teleopHint = !teleopAvailable
    ? language === 'ja'
      ? '使用不可 · リーダー未接続または無効'
      : 'Unavailable · leaders offline or disabled'
    : (teleopHints[runtimeMode] ?? t.teleoperationRequiresLeader)
  const insertOnly = taskMode === 'insert_only'
  const unscrew = taskMode === 'legacy'
  const selectBottle = taskMode === 'exp_insert'
  const awaitingModel = !insertOnly && !unscrew && !selectBottle
  const insertLabel = language === 'ja' ? '挿入' : 'Insert'
  const [status, setStatus] = useState<'idle' | 'recording' | 'thinking' | 'speaking'>('idle')
  const [errorText, setErrorText] = useState('')
  const [level, setLevel] = useState(0)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const analyserRef = useRef<AnalyserNode | null>(null)
  const silenceTimerRef = useRef<number | null>(null)
  const rafRef = useRef<number | null>(null)
  const speechStartedRef = useRef(false)
  const recordingStartedAtRef = useRef(0)
  const waitingAudioContextRef = useRef<AudioContext | null>(null)
  const waitingIntervalRef = useRef<number | null>(null)

  const canRecord = useMemo(() => typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia, [])

  const cleanupRecordingResources = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    if (silenceTimerRef.current !== null) {
      window.clearTimeout(silenceTimerRef.current)
      silenceTimerRef.current = null
    }
    mediaStreamRef.current?.getTracks().forEach((track) => track.stop())
    mediaStreamRef.current = null
    audioContextRef.current?.close().catch(() => {})
    audioContextRef.current = null
    analyserRef.current = null
    speechStartedRef.current = false
    setLevel(0)
  }

  const stopWaitingMusic = () => {
    if (waitingIntervalRef.current !== null) {
      window.clearInterval(waitingIntervalRef.current)
      waitingIntervalRef.current = null
    }
    waitingAudioContextRef.current?.close().catch(() => {})
    waitingAudioContextRef.current = null
  }

  const startWaitingMusic = () => {
    stopWaitingMusic()
    const AudioCtx =
      window.AudioContext ||
      (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!AudioCtx) {
      return
    }
    const context = new AudioCtx()
    waitingAudioContextRef.current = context
    const chords = [
      [293.66, 369.99],
      [329.63, 415.3],
      [369.99, 440.0],
      [329.63, 392.0],
    ]
    let index = 0

    const playNote = () => {
      if (!waitingAudioContextRef.current) {
        return
      }
      const now = context.currentTime
      const masterGain = context.createGain()
      masterGain.gain.setValueAtTime(0.0001, now)
      masterGain.gain.exponentialRampToValueAtTime(0.09, now + 0.08)
      masterGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.7)
      masterGain.connect(context.destination)

      const currentChord = chords[index % chords.length]
      currentChord.forEach((frequency, chordIndex) => {
        const oscillator = context.createOscillator()
        const gain = context.createGain()
        oscillator.type = chordIndex === 0 ? 'sine' : 'triangle'
        oscillator.frequency.value = frequency
        gain.gain.value = chordIndex === 0 ? 0.8 : 0.45
        oscillator.connect(gain)
        gain.connect(masterGain)
        oscillator.start(now)
        oscillator.stop(now + 0.72)
      })
      index += 1
    }

    playNote()
    waitingIntervalRef.current = window.setInterval(playNote, 780)
  }

  useEffect(() => {
    return () => {
      cleanupRecordingResources()
      stopWaitingMusic()
      audioRef.current?.pause()
    }
  }, [])

  useEffect(() => {
    if (status === 'thinking') {
      startWaitingMusic()
    } else {
      stopWaitingMusic()
    }
  }, [status])

  const getAudioMimeType = () => {
    if (typeof MediaRecorder === 'undefined') return ''
    const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', '']
    return candidates.find((candidate) => !candidate || MediaRecorder.isTypeSupported(candidate)) || ''
  }

  const stopRecording = () => {
    const recorder = mediaRecorderRef.current
    if (!recorder || recorder.state !== 'recording') return
    try {
      recorder.requestData()
    } catch {
      // Some browsers do not allow requestData() during shutdown.
    }
    const elapsedMs = Date.now() - recordingStartedAtRef.current
    const stop = () => {
      if (recorder.state === 'recording') {
        recorder.stop()
      }
    }
    if (elapsedMs < 750) {
      window.setTimeout(stop, 750 - elapsedMs)
    } else {
      stop()
    }
  }

  const handleVoiceResponse = async (response: Response) => {
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }
    const payload = await response.json()
    const transcript = typeof payload.transcript === 'string' ? payload.transcript.trim() : ''
    const reply = typeof payload.reply_text === 'string' ? payload.reply_text.trim() : ''
    setVoiceResult([transcript, reply].filter(Boolean).join(' · ') || null)
    if (payload.audio_base64 && payload.audio_mime_type) {
      setStatus('speaking')
      const audio = new Audio(`data:${payload.audio_mime_type};base64,${payload.audio_base64}`)
      audioRef.current = audio
      audio.onended = () => setStatus('idle')
      try {
        await audio.play()
      } catch {
        setStatus('idle')
      }
    } else {
      setStatus('idle')
    }
  }

  const toggleRecording = async () => {
    if (!canRecord) {
      setErrorText(t.micUnavailable)
      return
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      stopRecording()
      return
    }

    setErrorText('')
    setVoiceResult(null)
    setVoiceDetails(false)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      mediaStreamRef.current = stream
      const mimeType = getAudioMimeType()
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream)
      const audioContext = new AudioContext()
      const sourceNode = audioContext.createMediaStreamSource(stream)
      const analyser = audioContext.createAnalyser()
      analyser.fftSize = 2048
      sourceNode.connect(analyser)
      audioContextRef.current = audioContext
      analyserRef.current = analyser
      chunksRef.current = []
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data)
        }
      }
      recorder.onerror = () => {
        setStatus('idle')
        setErrorText(t.requestFailed)
      }
      recorder.onstop = async () => {
        try {
          setStatus('thinking')
          const blobType = recorder.mimeType || chunksRef.current[0]?.type || mimeType || 'audio/webm'
          const extension = extensionForAudioType(blobType)
          const blob = new Blob(chunksRef.current, { type: blobType })
          if (blob.size === 0) {
            setStatus('idle')
            setErrorText(t.micFailed)
            return
          }
          const form = new FormData()
          form.append('file', blob, `voice.${extension}`)
          form.append('language', language)
          const response = await fetch(`${apiBase}/api/voice/audio`, {
            method: 'POST',
            body: form,
          })
          await handleVoiceResponse(response)
        } catch {
          setStatus('idle')
          setErrorText(t.requestFailed)
        } finally {
          cleanupRecordingResources()
          mediaRecorderRef.current = null
        }
      }
      mediaRecorderRef.current = recorder
      recordingStartedAtRef.current = Date.now()
      setStatus('recording')
      recorder.start(250)

      const waveform = new Uint8Array(analyser.frequencyBinCount)
      const silenceThreshold = 0.02
      const silenceMs = 1000

      const monitorSilence = () => {
        const currentRecorder = mediaRecorderRef.current
        if (!currentRecorder || currentRecorder.state !== 'recording' || !analyserRef.current) {
          return
        }
        analyserRef.current.getByteTimeDomainData(waveform)
        let sumSquares = 0
        for (let i = 0; i < waveform.length; i += 1) {
          const centered = (waveform[i] - 128) / 128
          sumSquares += centered * centered
        }
        const rms = Math.sqrt(sumSquares / waveform.length)
        setLevel(Math.min(1, rms * 10))
        const hasSpeech = rms > silenceThreshold

        if (hasSpeech) {
          speechStartedRef.current = true
          if (silenceTimerRef.current !== null) {
            window.clearTimeout(silenceTimerRef.current)
            silenceTimerRef.current = null
          }
        } else if (speechStartedRef.current && silenceTimerRef.current === null) {
          silenceTimerRef.current = window.setTimeout(() => {
            if (mediaRecorderRef.current?.state === 'recording') {
              stopRecording()
            }
          }, silenceMs)
        }

        rafRef.current = requestAnimationFrame(monitorSilence)
      }

      rafRef.current = requestAnimationFrame(monitorSilence)
    } catch {
      setStatus('idle')
      cleanupRecordingResources()
      setErrorText(t.micFailed)
    }
  }

  const sleeping = runtimeMode === 'sleep'
  const moving = runtimeMode === 'going_to_sleep' || runtimeMode === 'returning_home'
  const running = runtimeMode === 'policy' || runtimeMode === 'waiting_for_high_level'
  const manual = ['teleop_prepare', 'human_teleop', 'teleop_preview'].includes(runtimeMode)
  const following = runtimeMode.startsWith('leader_follower')
  const modeText = !live
    ? hasReport
      ? say('Signal lost', '通信切断')
      : say('Offline', '未接続')
    : running
      ? say('Auto', '自動運転')
      : following
        ? runtimeMode === 'leader_follower'
          ? say('Teleoperation', '遠隔操作')
          : say('Preparing', '準備中')
        : manual
          ? say('Takeover', '手動操作')
          : runtimeMode === 'waiting'
            ? say('Idle', '待機中')
            : moving
              ? say('Moving', '移動中')
              : sleeping
                ? say('Asleep', '休止中')
                : runtimeMode === 'waiting_for_feedback'
                  ? say('Feedback lost', '関節情報待ち')
                  : runtimeModeLabel(runtimeMode, language)
  const taskStatus =
    !live || runtimeMode === 'waiting_for_feedback'
      ? say('Tasks unavailable', 'タスク実行不可')
      : sleeping
        ? say('Select Home to wake the arms', 'ホーム復帰で再開')
        : moving
          ? say('Wait for motion to finish', '移動完了待ち')
          : selectBottle
            ? t.selectBottle
            : running
              ? rinseAvailable && currentTask
                ? currentTask
                : say('Task running', '実行中')
              : manual || following
                ? say('Model tasks', 'モデルのタスク')
                : say('Start a task', 'タスクを開始')
  const run = checkpoint?.run || checkpoint?.model || checkpoint?.path
  const micText = !canRecord
    ? say('No mic', 'マイク不可')
    : status === 'recording'
      ? say('Send', '送信')
      : status === 'idle'
        ? say('Voice', '音声指示')
        : t[status]
  const micHint = !canRecord
    ? t.micUnavailable
    : !live
      ? say('Controller offline', 'コントローラー未接続')
      : say('Speak a command. Silence sends it automatically.', '音声で操作します。無音になると自動送信します。')
  const teleopStep = teleopHints[runtimeMode]
  const homeLabel = sleeping ? say('Wake & return', '復帰して移動') : say('To start pose', '初期位置へ')
  function action(task: Task) {
    const insert = task === 'insert'
    const taskNumber = insert ? '1' : task
    const bottleTask = insert || task === '1'
    const mismatch = bottleTask && !(insert ? insertOnly : unscrew)
    const reason = !mismatch
      ? null
      : awaitingModel
        ? say('No active model', 'モデル待ち')
        : insert
          ? selectBottle
            ? t.selectBottle
            : t.insertUnavailable
          : t.unscrewUnavailable
    const disabled =
      !hasReport ||
      ((!live || runtimeMode === 'waiting_for_feedback') && (bottleTask || task === '2' || task === '6')) ||
      mismatch ||
      !canDispatchTask(runtimeMode, taskNumber) ||
      (task === '6' && !teleopAvailable)
    const parks = task === '5' && sleepKeepsRuntime !== false
    const label = insert
      ? insertLabel
      : task === '1' && ja
        ? '開栓'
        : task === '3'
          ? !followerOnly
            ? say('Take over', '手動介入')
            : say('Stop policy', '自動運転停止')
          : task === '6'
            ? say('Teleoperate', '遠隔操作')
            : parks
              ? say('Sleep', '退避')
              : t.taskShortLabels[taskNumber]
    const note =
      !live && bottleTask
        ? null
        : (reason ??
          (task === '3'
            ? !followerOnly
              ? say('From last action', '直前の動作から')
              : say('Interrupt task', 'タスクを中断')
            : task === '6'
              ? teleopAvailable
                ? say('From start pose', '初期位置から')
                : say('Leaders unavailable', 'リーダー未接続')
              : task === '4'
                ? homeLabel
                : task === '5'
                  ? sleepKeepsRuntime === false
                    ? say('Park & exit', '退避して終了')
                    : say('Park both arms', '両腕を収納')
                  : null))
    const hint =
      reason ??
      (task === '6'
        ? teleopHint
        : parks
          ? say('Park both arms. Select Home to wake them.', '両腕を退避します。ホーム復帰で再開します。')
          : insert
            ? say('Insert the tube into the bottle.', 'チューブをボトルに挿入します。')
            : t.taskDescriptions[taskNumber])
    const selected =
      live &&
      (task === '3'
        ? manual
        : task === '6'
          ? following
          : task === '4'
            ? runtimeMode === 'returning_home'
            : task === '5'
              ? sleeping || runtimeMode === 'going_to_sleep'
              : running && !mismatch && !rinseAvailable)
    return (
      <button
        key={task}
        type="button"
        className="task-card compact"
        data-intent={insert ? 'insert' : task === '1' ? 'unscrew' : task === '2' ? 'rinse' : undefined}
        data-task={disabled ? undefined : taskNumber}
        data-running={selected}
        disabled={disabled}
        title={!hasReport ? say('Controller offline', 'コントローラー未接続') : hint}
        onClick={disabled ? undefined : () => void dispatchTask(taskNumber)}
      >
        <span className="pilot-task-symbol">
          {bottleTask ? <BottleTaskIcon insert={insert} /> : <PilotIcon name={TASK_ICONS[taskNumber]} />}
        </span>
        <span className="pilot-task-label">
          <strong>{label}</strong>
          {note && <small>{note}</small>}
        </span>
        {!disabled && <kbd>{taskNumber}</kbd>}
      </button>
    )
  }

  return (
    <section className="panel voice-panel control-center" aria-label={t.voiceTitle}>
      <header className="cc-head">
        <h2>{t.voiceTitle}</h2>
        <span
          title={live ? runtimeModeLabel(runtimeMode, language) : undefined}
          className="cc-status"
          role="status"
          data-live={live}
          data-active={live && (running || runtimeMode === 'human_teleop' || runtimeMode === 'leader_follower')}
        >
          {modeText}
        </span>
        <div className="pilot-voice-toolbar">
          <button
            className={'voice-orb ' + status}
            type="button"
            onClick={toggleRecording}
            title={micHint}
            disabled={
              !canRecord ||
              status === 'thinking' ||
              status === 'speaking' ||
              ((!live || runtimeMode === 'waiting_for_feedback') && status === 'idle')
            }
            style={{ ['--voice-level' as string]: level }}
            aria-pressed={status === 'recording'}
          >
            <PilotIcon name={!canRecord ? 'micOff' : status === 'recording' ? 'stop' : 'mic'} />
            <span aria-live="polite">{micText}</span>
          </button>
        </div>
        <ControlsGuide ja={ja} />
      </header>
      {(errorText || dispatchError) && (
        <p role="alert" className="cc-notice error">
          {errorText || dispatchError}
        </p>
      )}
      {status === 'recording' && (
        <p role="status" className="cc-notice">
          {micHint}
        </p>
      )}
      {voiceResult && (
        <div className="cc-reply">
          <button type="button" aria-expanded={voiceDetails} onClick={() => setVoiceDetails(!voiceDetails)}>
            <PilotIcon name="mic" />
            <span>{voiceResult}</span>
            <PilotIcon name="chevron" />
          </button>
        </div>
      )}

      <div className="pilot-task-groups">
        <section className="pilot-task-group cc-policy" aria-label={say('Model tasks', 'モデルのタスク')}>
          <button
            type="button"
            className="cc-model"
            data-active-checkpoint
            title={checkpoint?.path ?? say('View inference status', '推論の状態を確認')}
            onClick={(e) => openMonitor('results', e.currentTarget)}
          >
            <span className="cc-cube">
              <PilotIcon name="cube" />
            </span>
            <span className="cc-model-text">
              <span className="cc-model-title">
                {say('Checkpoint', '使用モデル')}
                {checkpoint && <b>{ja ? checkpoint.step + ' ステップ' : 'Step ' + checkpoint.step}</b>}
              </span>
              <span className="cc-model-name" data-run={!!run}>
                {run || say('No checkpoint reported', '情報なし')}
              </span>
            </span>
            <PilotIcon name="next" />
          </button>
          <div className="cc-section-head">
            <h3 title={live && running ? (currentTask ?? taskStatus) : taskStatus}>{taskStatus}</h3>
            <button className="cc-link" type="button" onClick={(e) => openMonitor('conditions', e.currentTarget)}>
              <PilotIcon name="tools" />
              {say('Conditions', '推論条件')}
            </button>
          </div>
          <div className="task-grid compact">
            {action('insert')}
            {action('1')}
            {rinseAvailable && action('2')}
          </div>
          <button type="button" className="cc-prompt" onClick={(e) => openMonitor('prompt', e.currentTarget)}>
            <span className="cc-prompt-title">
              <PilotIcon name="text" />
              {inferencePrompt
                ? live && running
                  ? say('Policy prompt', 'モデル入力')
                  : say('Last prompt', '前回の入力')
                : say('Prompt', 'プロンプト')}
              <span>
                {say('Inspect', '詳細')}
                <PilotIcon name="next" />
              </span>
            </span>
            <span className="cc-prompt-line" data-filled={!!inferencePrompt}>
              {inferencePrompt ||
                (running && live
                  ? say('Waiting for model input…', 'モデル入力を待っています…')
                  : say('The task and conditions form the prompt.', 'タスクと推論条件からプロンプトを作成します。'))}
            </span>
          </button>
        </section>

        <section className="pilot-task-group cc-manual">
          <div className="cc-section-head">
            <h3>{say('Manual control', '手動操作')}</h3>
            <span>{teleopAvailable && live ? say('Leader arms enabled', 'リーダー有効') : ''}</span>
          </div>
          <div className="task-grid compact">
            {action('3')}
            {action('6')}
          </div>
          {live && teleopStep && (
            <p role="status" className="cc-notice">
              {teleopStep}
            </p>
          )}
        </section>
        <section className="pilot-task-group cc-position">
          <div className="cc-section-head">
            <h3>{say('Arm position', 'アーム位置')}</h3>
            {live && sleeping && <span>{say('Home wakes the arms', 'ホーム復帰で再開')}</span>}
          </div>
          <div className="task-grid compact">
            {action('4')}
            {action('5')}
          </div>
          {unscrew && <StartPose language={language} />}
        </section>
      </div>
    </section>
  )
}
