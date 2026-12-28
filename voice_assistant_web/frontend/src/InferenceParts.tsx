import { useEffect, useRef, useState, type ReactNode } from 'react'
import { PilotIcon, type PilotIconName } from './components/PilotIcon'

export function CopyText({ value, ja }: { value: string; ja: boolean }) {
  const [state, set] = useState<'ok' | 'fail' | null>(null)
  const timeout = useRef<number>()
  useEffect(() => () => clearTimeout(timeout.current), [])
  async function copy() {
    let ok = false
    try {
      await navigator.clipboard.writeText(value)
      ok = true
    } catch {
      // Plain HTTP on the local station does not expose the Clipboard API.
      const field = document.createElement('textarea')
      field.value = value
      field.style.cssText = 'position:fixed;top:0;left:0;opacity:0;pointer-events:none'
      const focus = document.activeElement as HTMLElement | null
      document.getElementById('inference-monitor')?.append(field)
      try {
        field.select()
        ok = document.execCommand('copy')
      } catch {
        ok = false
      } finally {
        field.remove()
        focus?.focus({ preventScroll: true })
      }
    }
    set(ok ? 'ok' : 'fail')
    clearTimeout(timeout.current)
    timeout.current = window.setTimeout(() => set(null), 2000)
  }
  return (
    <button type="button" className="im-link" onClick={copy} aria-live="polite">
      <svg
        viewBox="0 0 20 20"
        width="16"
        height="16"
        stroke="currentColor"
        strokeWidth="1.5"
        fill="none"
        aria-hidden="true"
      >
        <rect x="7" y="7" width="10" height="10" rx="2" />
        <path d="M5 13a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h6a2 2 0 0 1 2 2" />
      </svg>
      {state === 'ok'
        ? ja
          ? 'コピー済み'
          : 'Copied'
        : state === 'fail'
          ? ja
            ? 'コピー失敗'
            : 'Copy failed'
          : ja
            ? 'コピー'
            : 'Copy'}
    </button>
  )
}

export function Heading({ icon, title, children }: { icon: PilotIconName; title: string; children?: ReactNode }) {
  return (
    <div className="im-heading">
      <h3>
        <PilotIcon name={icon} />
        {title}
      </h3>
      {children}
    </div>
  )
}

export function PolicyInput({
  value,
  ja,
  archived = false,
  more,
  live,
}: {
  live: boolean
  value?: string | null
  ja: boolean
  archived?: boolean
  more?: () => void
}) {
  return (
    <section className="im-block im-input">
      <Heading
        icon="text"
        title={
          archived
            ? ja
              ? '前回の入力を再構成'
              : 'Reconstructed prompt'
            : ja
              ? '直近のモデル入力'
              : 'Latest policy input'
        }
      >
        <div className="im-links">
          {value && <CopyText value={value} ja={ja} />}
          {more && (
            <button className="im-link" type="button" onClick={more}>
              {ja ? '詳細' : 'Inspect'}
              <PilotIcon name="next" />
            </button>
          )}
        </div>
      </Heading>
      {value && !live && !archived && (
        <p className="im-alert prior">
          {ja ? '最終受信時の入力です。' : 'Last received input. Live updates are unavailable.'}
        </p>
      )}
      {value ? (
        <pre className="im-code" tabIndex={0} lang="en">
          {value}
        </pre>
      ) : (
        <div className="im-prompt-empty">
          <span aria-hidden="true">›_</span>
          <div>
            <b>
              {!live
                ? ja
                  ? '実行状態を取得できません'
                  : 'Runtime unavailable'
                : ja
                  ? '入力待ち'
                  : 'Waiting for inference'}
            </b>
            <p>
              {!live
                ? ja
                  ? '再接続を待っています。'
                  : 'Waiting for a connection to the robot.'
                : ja
                  ? 'モデルが受け取ったプロンプトがここに表示されます。'
                  : 'The prompt will appear here when the policy receives it.'}
            </p>
          </div>
        </div>
      )}
    </section>
  )
}

type RuntimeFields = { operator: string | null; rating: number | null; camera_low_position: 'front' | 'rear' | null }
export function RuntimeFields({
  values,
  ja,
  edit,
  live,
}: {
  values: RuntimeFields
  ja: boolean
  edit?: () => void
  live: boolean
}) {
  const { operator, rating, camera_low_position: pos } = values
  const none = ja ? '指定なし' : 'Unspecified'
  return (
    <section className="im-block im-runtime">
      <Heading
        icon="tools"
        title={
          live ? (ja ? '実行時の条件' : 'Runtime conditions') : ja ? '最後に受信した条件' : 'Last reported conditions'
        }
      >
        {edit && (
          <button className="im-link" type="button" onClick={edit}>
            {ja ? '条件を設定' : 'Configure'}
            <PilotIcon name="next" />
          </button>
        )}
      </Heading>
      <dl className="im-fields">
        <div>
          <dt>{ja ? '操作者' : 'Operator'}</dt>
          <dd>{operator || none}</dd>
        </div>
        <div>
          <dt>{ja ? '下部カメラ' : 'Lower camera'}</dt>
          <dd>
            {pos === 'front' ? (ja ? '手前側' : 'Near side') : pos === 'rear' ? (ja ? '奥側' : 'Far side') : none}
          </dd>
        </div>
        <div>
          <dt>{ja ? '評価' : 'Rating'}</dt>
          <dd>{rating == null ? none : rating + ' / 5'}</dd>
        </div>
      </dl>
    </section>
  )
}
