import { useState } from 'react'
import { MonitorDrawer } from './MonitorDrawer'
import { ValueMonitorPanel } from './ValueMonitorPanel'
import { ValueReplay } from './ValueReplay'
import { RecordingReview, recordingReviewTitle } from './RecordingReview'

export type ValueView = 'value' | 'frames' | 'recordings'
export const valueTitle = (language: string) => (language === 'ja' ? '価値評価' : 'Value')

export function ValueMonitorDrawer({
  open,
  language,
  onClose,
  requestedView,
  initialRollout,
}: {
  open: boolean
  language: string
  onClose: () => void
  requestedView: ValueView
  initialRollout: string | null
}) {
  const [view, setView] = useState<ValueView>(requestedView)
  const ja = language === 'ja'
  return (
    <MonitorDrawer<ValueView>
      id="value-monitor"
      icon="value"
      title={valueTitle(language)}
      open={open}
      language={language}
      onClose={onClose}
      requestedView={requestedView}
      view={view}
      setView={setView}
      items={[
        {
          key: 'value',
          icon: 'inference',
          title: ja ? 'リアルタイム評価' : 'Live value',
          short: ja ? 'ライブ' : 'Live value',
        },
        {
          key: 'frames',
          icon: 'focus',
          title: ja ? 'フレーム再生' : 'Frame replay',
          short: ja ? 'コマ送り' : 'Frame replay',
        },
        {
          key: 'recordings',
          icon: 'play',
          title: recordingReviewTitle(language),
          short: ja ? '録画の確認' : 'Recordings',
          wide: true,
        },
      ]}
    >
      {() => (
        <>
          <div role="tabpanel" id="im-value" aria-labelledby="im-tab-value" hidden={view !== 'value'}>
            {open && view === 'value' && <ValueMonitorPanel open language={language} />}
          </div>
          <div role="tabpanel" id="im-frames" aria-labelledby="im-tab-frames" hidden={view !== 'frames'}>
            <section className="value-monitor-panel im-block">
              <ValueReplay open={open && view === 'frames'} language={language} />
            </section>
          </div>
          <div role="tabpanel" id="im-recordings" aria-labelledby="im-tab-recordings" hidden={view !== 'recordings'}>
            {open && view === 'recordings' && <RecordingReview language={language} initialRollout={initialRollout} />}
          </div>
        </>
      )}
    </MonitorDrawer>
  )
}
