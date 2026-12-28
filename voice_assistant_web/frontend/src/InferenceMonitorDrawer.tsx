import { useState, type ComponentProps, type ReactNode } from 'react'
import { useActiveCheckpoint } from './ActiveCheckpoint'
import { HighLevelPanel } from './HighLevelPanel'
import { InferenceSettingsPanel } from './InferenceSettingsPanel'
import { SolPromptPanel } from './SolPromptPanel'
import { MonitorDrawer } from './MonitorDrawer'
import { PilotIcon } from './components/PilotIcon'
import { runtimeModeLabel } from './i18n'
import { CopyText, PolicyInput, RuntimeFields } from './InferenceParts'
type View = 'results' | 'conditions' | 'prompt'
type Props = Omit<
  ComponentProps<typeof InferenceSettingsPanel>,
  'open' | 'language' | 'live' | 'onDirty' | 'hasReport'
> & {
  open: boolean
  onClose: () => void
  language: string
  inferencePrompt: string | null
  runtimeMode: string
  controls?: ReactNode
  requestedView?: View
  live: boolean
  currentTask: string | null
  hasReport: boolean
}

export function inferenceMonitorTitle(language: string) {
  return language === 'ja' ? '推論' : language === 'zh' ? '推理监视' : 'Inference'
}

const layers = (
  <svg className="im-stack" viewBox="0 0 255 140" aria-hidden="true" fill="none">
    <defs>
      <pattern id="im-grid" width="28" height="16" patternUnits="userSpaceOnUse">
        <path d="M0 0L28 16M28 0L0 16" stroke="#8596b8" strokeWidth=".6" opacity=".34" />
      </pattern>
      <linearGradient id="im-plate" x1="0" x2="1" y1="0" y2="1">
        <stop stopColor="#fff2ad" />
        <stop offset="1" stopColor="#ffbc18" />
      </linearGradient>
    </defs>
    <path fill="url(#im-grid)" d="M0 0h255v140H0z" />
    {[0, 1, 2, 3].map((i) => (
      <g key={i} transform={`translate(140 ${94 - 17 * i})`}>
        <path
          d="M-56 0v5L0 37l56-32V0"
          fill={i === 3 ? '#bc8011' : '#232a37'}
          stroke={i === 3 ? '#fcc935' : '#8e9ab0'}
        />
        <path
          d="M-56 0 0-32 56 0 0 32Z"
          fill={i === 3 ? 'url(#im-plate)' : '#353e50'}
          stroke={i === 3 ? '#ffef92' : '#aab6c9'}
        />
        <path d="M0 32v5" stroke="#fff" opacity=".6" />
        {i === 3 && <path d="M-28 0 0-16 28 0 0 16Z M-14 0 0-8 14 0 0 8Z" stroke="#5f471d" strokeWidth="1.5" />}
      </g>
    ))}
    <path d="m45 60 28-16m132 42 34-20M71 102l30 17" stroke="#ffce51" />
    {[
      [45, 60],
      [239, 66],
      [71, 102],
    ].map(([x, y]) => (
      <circle key={x} cx={x} cy={y} fill="#ffce51" r="2.6" />
    ))}
  </svg>
)

function Checkpoint({ ja, compact }: { ja: boolean; compact: boolean }) {
  const active = useActiveCheckpoint()
  const [show, setShow] = useState(false)
  return (
    <section className={'im-model' + (compact ? ' compact' : '')} data-active-checkpoint>
      <button
        className="im-model-toggle"
        type="button"
        disabled={!active}
        aria-expanded={show}
        onClick={() => setShow(!show)}
      >
        {!compact && layers}
        <span className="im-kicker">
          <PilotIcon name="cube" />
          {active ? (ja ? '使用中のチェックポイント' : 'Active checkpoint') : ja ? '動作モデル' : 'Policy model'}
        </span>
        <span className="im-run">
          {active
            ? active.run || active.model || active.path
            : ja
              ? 'チェックポイント情報なし'
              : 'No checkpoint reported'}
        </span>
        {active && <span className="im-step">{ja ? active.step + ' ステップ' : 'Step ' + active.step}</span>}
        {active && (
          <span className="im-info">
            {show ? (ja ? '閉じる' : 'Hide details') : ja ? '詳細' : 'Model details'}
            <PilotIcon name="chevron" />
          </span>
        )}
      </button>
      {show && active && (
        <div className="im-detail">
          <b>{ja ? 'モデル設定' : 'Model config'}</b>
          <code>{active.model}</code>
          <div>
            <b>{ja ? 'パス' : 'Checkpoint path'}</b>
            <CopyText ja={ja} value={active.path} />
          </div>
          <code>{active.path}</code>
        </div>
      )}
    </section>
  )
}

export function InferenceMonitorDrawer({
  open,
  onClose,
  language,
  inferencePrompt,
  runtimeMode,
  controls,
  requestedView = 'results',
  live,
  currentTask,
  hasReport,
  ...conditions
}: Props) {
  const [view, setView] = useState<View>(requestedView)
  const [dirty, setDirty] = useState(false)
  const ja = language === 'ja'
  const lang = ja ? 'ja' : 'en'
  const title = inferenceMonitorTitle(language)
  return (
    <MonitorDrawer<View>
      id="inference-monitor"
      icon="inference"
      title={title}
      open={open}
      language={language}
      onClose={onClose}
      requestedView={requestedView}
      view={view}
      setView={setView}
      status={
        <span className="im-mode" data-live={live} data-mode={runtimeMode}>
          {!live ? (ja ? '更新待ち' : 'No live data') : runtimeModeLabel(runtimeMode, language)}
        </span>
      }
      items={[
        { key: 'results', icon: 'quad', title: ja ? '概要' : 'Overview' },
        { key: 'conditions', icon: 'tools', title: ja ? '推論条件' : 'Conditions', dirty },
        { key: 'prompt', icon: 'text', title: ja ? 'プロンプト' : 'Prompt' },
      ]}
    >
      {(select) => (
        <>
          {open && <Checkpoint key={view} ja={ja} compact={view !== 'results'} />}
          <div role="tabpanel" id="im-results" aria-labelledby="im-tab-results" hidden={view !== 'results'}>
            <HighLevelPanel
              open={open && view === 'results'}
              language={language}
              inferencePrompt={inferencePrompt}
              runtimeMode={runtimeMode}
              controls={open && view === 'results' ? controls : undefined}
              currentTask={live ? currentTask : null}
              inspect={() => select('prompt')}
              live={live}
              fields={
                hasReport && <RuntimeFields ja={ja} live={live} values={conditions} edit={() => select('conditions')} />
              }
            />
          </div>
          <div role="tabpanel" id="im-conditions" aria-labelledby="im-tab-conditions" hidden={view !== 'conditions'}>
            <InferenceSettingsPanel
              {...conditions}
              open={open && view === 'conditions'}
              language={lang}
              live={live}
              hasReport={hasReport}
              onDirty={setDirty}
            />
          </div>
          <div role="tabpanel" id="im-prompt" aria-labelledby="im-tab-prompt" hidden={view !== 'prompt'}>
            <PolicyInput ja={ja} value={inferencePrompt} live={live} />
            <SolPromptPanel open={open && view === 'prompt'} inferencePrompt={inferencePrompt} language={lang} />
          </div>
        </>
      )}
    </MonitorDrawer>
  )
}
