import { useEffect, useState } from 'react'
import { apiBase } from './services/api'
import { Heading, CopyText } from './InferenceParts'
import type { AppLanguage } from './i18n'

type PromptContract = {
  version: string
  system_prompt_en: string
  system_prompt_zh: string
  response_schema: unknown
  user_text_template: unknown
  camera_keys: string[]
}

type ManualConditioning = { standard_tasks: string[]; current_task: string; mistake: string }

export function SolPromptPanel({
  open,
  inferencePrompt,
  language,
}: {
  open: boolean
  inferencePrompt: string | null
  language: AppLanguage
}) {
  const ja = language === 'ja'
  const t = (en: string, japanese: string) => (ja ? japanese : en)
  const [manual, setManual] = useState<ManualConditioning | null>(null)
  const [prompt, setPrompt] = useState<PromptContract | null>(null)
  const [disabled, setDisabled] = useState(false)
  const [failed, setFailed] = useState(false)
  const [promptLanguage, setPromptLanguage] = useState<'en' | 'zh'>('en')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    setPrompt(null)
    setManual(null)
    setFailed(false)
    setDisabled(false)
    void (async () => {
      try {
        const response = await fetch(`${apiBase}/api/high-level/status`, {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (data.manual_conditioning) {
          if (!controller.signal.aborted) setManual(data.manual_conditioning)
          return
        }
        const contract = data.prompt_contract
        if (!contract?.system_prompt_en || !contract?.system_prompt_zh) {
          if (!controller.signal.aborted && data.status === 'not_configured') {
            setDisabled(true)
            return
          }
          throw new Error('Sol prompt unavailable')
        }
        if (!controller.signal.aborted) setPrompt(contract)
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      }
    })()
    return () => controller.abort()
  }, [open, attempt])

  if (manual) {
    const task = manual.current_task.replace(/\.$/, '')
    const mistake = manual.mistake.replace(/\.$/, '')
    const preview = [
      'Task: Twist off the bottle cap;',
      'Camera low: <when set>;',
      'Operator: <when set>;',
      task ? `Current task: ${task};` : 'Current task:;',
      `Mistake: ${mistake};`,
      'State: <joint-state tokens>;',
      'Action:',
    ].join('\n')
    return (
      <section className="im-block im-contract" aria-label={t('58-repo model prompt', '58-repo モデルのプロンプト')}>
        {!inferencePrompt && (
          <>
            <Heading icon="parameters" title={t('Template preview', 'テンプレートのプレビュー')} />
            <pre className="im-code" tabIndex={0} lang="en">
              {preview}
            </pre>
          </>
        )}
        <details className="im-expand">
          <summary>{t('Six base tasks', '基本タスク（6 種類）')}</summary>
          <ol lang="en">
            {manual.standard_tasks.map((task) => (
              <li key={task}>{task}</li>
            ))}
          </ol>
        </details>
      </section>
    )
  }

  return (
    <section className="im-block im-contract" aria-label={t('Sol prompt', 'Sol のプロンプト')}>
      <Heading title={t('Sol system prompt', 'Sol システムプロンプト')} icon="parameters">
        {prompt && (
          <CopyText ja={ja} value={promptLanguage === 'en' ? prompt.system_prompt_en : prompt.system_prompt_zh} />
        )}
      </Heading>
      {disabled ? (
        <p className="im-sub">
          {t('Sol is not configured for this runtime.', 'この構成では Sol が設定されていません。')}
        </p>
      ) : prompt ? (
        <>
          <p className="conditioning-prompt-version">{prompt.version}</p>
          <div className="im-segments" role="group" aria-label={t('Prompt language', 'プロンプトの表示言語')}>
            <button type="button" aria-pressed={promptLanguage === 'en'} onClick={() => setPromptLanguage('en')}>
              {t('English · sent to Sol', '英語（Sol に送信する原文）')}
            </button>
            <button type="button" aria-pressed={promptLanguage === 'zh'} onClick={() => setPromptLanguage('zh')}>
              {t('中文对照', '中国語（参考訳）')}
            </button>
          </div>
          <pre
            className="im-code"
            lang={promptLanguage === 'zh' ? 'zh-Hans' : 'en'}
            tabIndex={0}
            aria-label={
              promptLanguage === 'en'
                ? t('English system prompt sent to Sol', 'Sol に送信する英語のシステムプロンプト')
                : t('Sol 系统提示词中文对照', 'Sol のシステムプロンプトの中国語参考訳')
            }
          >
            {promptLanguage === 'en' ? prompt.system_prompt_en : prompt.system_prompt_zh}
          </pre>
          <details className="im-expand">
            <summary>{t(promptLanguage === 'en' ? 'Input & output' : '输入与输出', '入出力仕様')}</summary>
            <p>
              {t(promptLanguage === 'en' ? 'Cameras' : '相机', '入力カメラ')} · {prompt.camera_keys.join(', ')}
            </p>
            <h4>{t(promptLanguage === 'en' ? 'User template' : '用户模板', 'ユーザープロンプトのテンプレート')}</h4>
            <pre>{JSON.stringify(prompt.user_text_template, null, 2)}</pre>
            <h4>{t(promptLanguage === 'en' ? 'Response schema' : '响应格式', '応答スキーマ')}</h4>
            <pre>{JSON.stringify(prompt.response_schema, null, 2)}</pre>
          </details>
        </>
      ) : (
        <>
          <p role="status">
            {failed
              ? t(
                  'The inference service did not provide a Sol prompt.',
                  '推論サービスから Sol のプロンプトを取得できませんでした。',
                )
              : t('Loading the Sol prompt…', 'Sol のプロンプトを読み込み中…')}
          </p>
          {failed && (
            <button type="button" className="ghost-button" onClick={() => setAttempt((n) => n + 1)}>
              {t('Retry', '再読み込み')}
            </button>
          )}
        </>
      )}
    </section>
  )
}
