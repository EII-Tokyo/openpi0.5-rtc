import { useEffect, useMemo, useRef, useState } from 'react'
import { ExposureControl } from './ExposureControl'
import { PilotIcon } from './PilotIcon'
import { AppLanguage, translations } from '../i18n'
import { apiBase } from '../services/api'

type Props = {
  taskMode?: string
  inferencePrompt: string | null
  language: AppLanguage
  dispatchTask: (taskNumber: string) => Promise<void>
  dispatchError: string
}

const TASK_GROUPS = [
  { id: 'tasks', labels: { en: 'Tasks', ja: '作業タスク' }, tasks: ['1', '2'] },
  { id: 'robot-actions', labels: { en: 'Robot actions', ja: 'ロボット操作' }, tasks: ['3', '4', '6', '5'] },
] as const
const TASK_ICONS = { 1: 'cap', 2: 'rinse', 3: 'manual', 4: 'home', 5: 'power', 6: 'demo' } as const

const extensionForAudioType = (mimeType: string) => {
  const normalized = mimeType.split(';', 1)[0].trim().toLowerCase()
  if (normalized === 'audio/mp4') return 'm4a'
  if (normalized === 'audio/ogg') return 'ogg'
  if (normalized === 'audio/wav') return 'wav'
  if (normalized === 'audio/mpeg') return 'mp3'
  return 'webm'
}

export function VoicePanel({ taskMode, inferencePrompt, language, dispatchTask, dispatchError }: Props) {
  const t = translations[language]
  const insertOnly = taskMode === 'insert_only'
  const unscrewUnavailable = insertOnly || taskMode === 'exp_insert'
  const insertLabel = language === 'ja' ? '挿入' : 'Insert'
  // Both tokenizer versions ship in existing checkpoints.
  const currentTask = insertOnly && inferencePrompt ? insertLabel : inferencePrompt
    ?.match(/(?:^|\n)Current task:[ \t]*(.*?)(?=[,;][ \t]*State:|;?[ \t]*(?:\r?\n|$))/m)?.[1].trim()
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

  const canRecord = useMemo(
    () => typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia,
    [],
  )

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
    const AudioCtx = window.AudioContext || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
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

  return (
    <section className="panel voice-panel">
      <div className="panel-header pilot-controls-heading">
        <h2>{t.voiceTitle}</h2>
        <div className="pilot-voice-toolbar">
          <span className="pilot-voice-status" aria-live="polite">
            {status === 'idle' ? canRecord ? '' : t.micUnavailable : t[status]}
          </span>
          <button
            className={`voice-orb ${status}`}
            type="button"
            onClick={toggleRecording}
            disabled={!canRecord}
            title={canRecord ? t.autoSendHint : t.micUnavailable}
            style={{ ['--voice-level' as string]: String(level) }}
          >
            <PilotIcon name={status === 'recording' ? 'stop' : 'mic'} />
            {status === 'recording' ? t.stop : t.talk}
          </button>
        </div>
      </div>
      {errorText && <p className="voice-error" role="alert">{errorText}</p>}

      <ExposureControl language={language} />

      <section className="voice-prompt-panel" aria-labelledby="inference-task-heading">
        <h3 id="inference-task-heading">{language === 'ja' ? '現在のタスク' : 'Current task'}</h3>
        <p className="inference-prompt-text">
          {currentTask || (language === 'ja' ? 'タスクの開始待ち' : 'Waiting for task…')}
        </p>
      </section>

      <div className="pilot-task-groups">
        {TASK_GROUPS.map(({ id, labels, tasks }) => {
          const visible = insertOnly && id === 'tasks' ? (['insert', '1'] as const) : tasks
          return <section key={id} className="pilot-task-group" aria-label={labels[language]}>
            <h3>{labels[language]}</h3>
            <div className="task-grid compact">
              {visible.map(task => {
                const insert = task === 'insert'
                const taskNumber = insert ? '1' : task
                // The runtime interprets task 1 as Insert while an insertion policy is loaded.
                const disabled = task === '1' && unscrewUnavailable
                const label = insert ? insertLabel : t.taskShortLabels[taskNumber]
                return (
                  <button
                    key={task}
                    type="button"
                    className="task-card compact"
                    data-task={!disabled ? taskNumber : undefined}
                    disabled={disabled}
                    onClick={!disabled ? () => void dispatchTask(taskNumber) : undefined}
                    title={insert ? insertLabel : t.taskDescriptions[taskNumber]}
                  >
                    <span className="pilot-task-symbol"><PilotIcon name={insert ? 'insert' : TASK_ICONS[taskNumber]} /></span>
                    <span className="pilot-task-label">
                      <strong>{label}</strong>
                      {disabled && <small>{t.unscrewUnavailable}</small>}
                      {task === '6' && <small>{t.teleoperationRequiresLeader}</small>}
                    </span>
                  </button>
                )
              })}
            </div>
          </section>
        })}
        {dispatchError && <p className="voice-error inline-error" role="alert">{dispatchError}</p>}
      </div>
    </section>
  )
}
