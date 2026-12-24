import { useEffect, useRef, useState, type ComponentProps, type ReactNode } from 'react'
import { HighLevelPanel } from './HighLevelPanel'
import { InferenceSettingsPanel } from './InferenceSettingsPanel'
import { SolPromptPanel } from './SolPromptPanel'
import { ValueMonitorPanel } from './ValueMonitorPanel'
import { RecordingReview, recordingReviewTitle } from './RecordingReview'
import './inference-monitor.css'

type View = 'results' | 'conditions' | 'prompt' | 'value' | 'recordings'
type Props = Omit<ComponentProps<typeof InferenceSettingsPanel>, 'open' | 'language'> & {
  open: boolean
  onClose: () => void
  language: string
  inferencePrompt: string | null
  runtimeMode: string
  controls?: ReactNode
  initialRecordings?: boolean
  initialRollout?: string | null
}

export function inferenceMonitorTitle(language: string) {
  return language === 'ja' ? '推論' : language === 'zh' ? '推理监视' : 'Inference'
}

export function InferenceMonitorDrawer({ open, onClose, language, inferencePrompt, runtimeMode, controls,
  initialRecordings = false, initialRollout = null, ...conditions }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [view, setView] = useState<View>(initialRecordings ? 'recordings' : 'results')
  const title = inferenceMonitorTitle(language)
  const controlLanguage = language === 'ja' ? 'ja' : 'en'
  const labels = language === 'ja' ? { results: 'Sol の応答', conditions: '推論条件', prompt: 'プロンプト', value: '価値評価' }
    : language === 'zh' ? { results: 'Sol 结果', conditions: '推理条件', prompt: '提示词', value: 'Value 曲线' }
    : { results: 'Sol results', conditions: 'Conditions', prompt: 'Prompt', value: 'Value' }

  useEffect(() => {
    const element = dialog.current
    if (open && !element?.open) element?.showModal()
    else if (!open && element?.open) element.close()
  }, [open])

  return <dialog ref={dialog} id="inference-monitor"
    className={`inference-settings-drawer inference-monitor-drawer${view === 'recordings' ? ' is-recording-review' : ''}`}
    aria-labelledby="inference-monitor-title" onClose={onClose}
    onCancel={event => { event.preventDefault(); onClose() }}
    onClick={event => {
      if (event.target !== event.currentTarget) return
      const rect = event.currentTarget.getBoundingClientRect()
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) onClose()
    }}>
    <div className="motor-drawer-header">
      <h2 id="inference-monitor-title">{title}</h2>
      <button className="conditioning-close" type="button" aria-label={language === 'ja' ? '推論画面を閉じる' : `Close ${title}`} onClick={onClose} />
    </div>
    <div className="inference-monitor-views" role="group" aria-label={title}>
      {(['results', 'conditions', 'prompt', 'value', 'recordings'] as const).map(item => (
        <button className="ghost-button" type="button" key={item} aria-pressed={view === item}
          onClick={() => setView(item)}>{item === 'recordings' ? recordingReviewTitle(language) : labels[item]}</button>
      ))}
    </div>
    <div hidden={view !== 'results'}>
      <HighLevelPanel open={open && view === 'results'} language={language} inferencePrompt={inferencePrompt}
        runtimeMode={runtimeMode} controls={open && view === 'results' ? controls : undefined} />
    </div>
    <div hidden={view !== 'conditions'}>
      <InferenceSettingsPanel {...conditions} open={open && view === 'conditions'} language={controlLanguage} />
    </div>
    <div hidden={view !== 'prompt'}>
      <SolPromptPanel open={open && view === 'prompt'} inferencePrompt={inferencePrompt} language={controlLanguage} />
    </div>
    <div hidden={view !== 'value'}>
      <ValueMonitorPanel open={open && view === 'value'} language={language} />
    </div>
    {open && view === 'recordings' && <RecordingReview language={language} initialRollout={initialRollout} />}
  </dialog>
}
