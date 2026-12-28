import { Heading, PolicyInput } from './InferenceParts'
import { useEffect, useState } from 'react'
import { apiBase } from './services/api'
import { PilotIcon } from './components/PilotIcon'
import './high-level.css'
import type { ReactNode } from 'react'

type Timing = { api_latency_seconds?: number | null; end_to_end_seconds?: number | null; reason?: string | null }
type Sorting = {
  target?: string
  target_zh?: string
  destination_bin?: string
  two_arms?: boolean
  result?: Record<string, unknown>
  error?: string
  prompt?: string
  prompt_replayed?: boolean
}
type Result = Timing & {
  prediction?: Record<string, unknown>
  status?: string
  error?: string
  requested_unix?: number | null
  returned_unix?: number | null
  id?: string
  seq: number
  applied: boolean | null
  current_task: string
  bottle_description: string
  memory: string
  latency_seconds: number
  observation_unix: number | null
}
type Snapshot = Timing & {
  task_only?: boolean
  mistake?: string
  manual_conditioning?: { current_task: string; mistake: string }
  binary_current_task?: boolean
  sorting?: Sorting
  request_started_unix?: number | null
  active_request_seq?: number | null
  result_from_previous_episode?: boolean
  applied?: boolean | null
  request_interval_seconds?: number
  enabled?: boolean
  status?: string
  model?: string
  service_tier?: string
  checkpoint_step?: number | string
  current_task_index?: number | null
  current_task?: string
  bottle_description?: string
  memory?: string
  observation_unix?: number | null
  latency_seconds?: number | null
  submitted?: number
  completed?: number
  inflight?: number
  discarded?: number
  error?: string | null
  recent_results?: Result[]
  updated_unix?: number
  status_age_seconds?: number
}
const texts = {
  en: {
    apiLatency: 'API latency',
    endToEnd: 'End-to-end',
    discardReason: 'Discard reason',
    api_over_4_seconds: 'API exceeded 4 s',
    api_over_deadline: 'API timeout',
    reply_over_4_seconds: 'End-to-end exceeded 4 s (old rule)',
    superseded_by_newer_reply: 'Superseded',
    episode_reset_or_closed: 'Episode ended or reset',
    request_or_parse_failed: 'Request or validation failed',
    request: 'Request',
    returned: 'Returned',
    result: 'Result',
    failed: 'Failed',
    requestLatency: 'Sol requests',
    recent: 'Last 20 · Full log on 103',
    elapsed: 'Elapsed',
    noRequest: 'No request in flight',
    previous: 'Previous episode · inactive',
    pendingDecision: 'Application not confirmed',
    interval: 'Min interval',
    title: 'High-level results',
    task: 'Current task',
    bottle: 'Bottle description',
    memory: 'Memory',
    empty: 'Empty',
    none: 'Awaiting result…',
    frequency: 'Current frames',
    latency: 'Response latency',
    age: 'Image age',
    pending: 'In flight',
    discarded: 'Discarded replies',
    history: 'Recent replies',
    applied: 'Applied',
    ignored: 'Ignored',
    unavailable: 'High-level status is unavailable',
    modes: {
      waiting_result: 'Waiting for the first reply · no new actions',
      error: 'Error',
      ready: 'Ready · starts with inference',
      running: 'Running',
      idle: 'Idle',
      waiting_gpu: 'Prepared · waiting for GPU',
      downloading: 'Preparing checkpoint',
      not_configured: 'Not configured',
      stopped: 'Stopped',
    },
  },
  ja: {
    apiLatency: 'API 応答時間',
    endToEnd: '処理全体の所要時間',
    discardReason: '破棄理由',
    api_over_4_seconds: 'API 応答に 4 秒以上かかりました',
    api_over_deadline: 'API 応答がタイムアウトしました',
    reply_over_4_seconds: '処理全体で 4 秒を超過（旧ルール）',
    superseded_by_newer_reply: '後続の応答がすでに適用済み',
    episode_reset_or_closed: 'エピソードが終了またはリセット済み',
    request_or_parse_failed: 'リクエストまたは応答の検証に失敗',
    request: 'リクエスト',
    returned: '応答時刻',
    result: '結果',
    failed: '失敗',
    requestLatency: 'Sol リクエスト',
    recent: '直近 20 件 · 全件のログは 103 に保存',
    elapsed: '処理中の経過時間',
    noRequest: '処理中のリクエストなし',
    previous: '前のエピソードの最終応答（参照用）',
    pendingDecision: '適用を確認中',
    interval: '最小リクエスト間隔',
    title: '上位モデルの結果',
    task: '現在のタスク',
    bottle: 'ボトルの説明',
    memory: 'メモリー（完了済みの動作）',
    empty: '空',
    none: '最初の応答待ち…',
    frequency: '4 台の最新画像を使用 · 応答後に更新',
    latency: '応答遅延',
    age: '画像取得からの経過時間',
    pending: '処理中',
    discarded: '破棄した応答',
    history: '最近の応答',
    applied: '反映',
    ignored: '破棄',
    unavailable: '上位モデルの状態を取得できません',
    modes: {
      waiting_result: '初回応答待ち（動作指令は保留中）',
      error: 'エラー',
      ready: '準備完了 · 推論開始待ち',
      running: '実行中',
      idle: '待機中',
      waiting_gpu: '準備済み · GPU待ち',
      downloading: 'モデル準備中',
      not_configured: '未設定',
      stopped: '停止',
    },
  },
  zh: {
    apiLatency: 'API 耗时',
    endToEnd: '端到端耗时',
    discardReason: '丢弃原因',
    api_over_4_seconds: 'API 耗时超过 4 秒',
    api_over_deadline: 'API 耗时超过时限',
    reply_over_4_seconds: '端到端超过 4 秒（旧规则）',
    superseded_by_newer_reply: '更新的回复已采用',
    episode_reset_or_closed: '任务结束或重置',
    request_or_parse_failed: '请求或校验失败',
    request: '请求',
    returned: '返回时间',
    result: '结果',
    failed: '失败',
    requestLatency: '每次 Sol 请求延迟',
    recent: '最近20次请求 · 完整记录保留在103',
    elapsed: '当前请求已等待',
    noRequest: '当前没有进行中的请求',
    previous: '上次任务的最后返回，仅供查看，不是当前执行指令',
    pendingDecision: '未确认采用',
    interval: '最短请求间隔',
    title: 'High level · 高层结果',
    task: '当前任务',
    bottle: '瓶子描述',
    memory: 'Memory · 已完成的任务',
    empty: '空',
    none: '等待第一次返回',
    frequency: '四路当前图片 · 无历史图片 · 等待返回后继续更新',
    latency: '请求返回耗时',
    age: '图像距今',
    pending: '正在请求',
    discarded: '已丢弃的返回',
    history: '最近的返回',
    applied: '已采用',
    ignored: '已丢弃',
    unavailable: '暂时无法读取高层状态',
    modes: {
      waiting_result: '等待首次返回，暂不输出新动作',
      error: '发生错误',
      ready: '已就绪，等待开始推理',
      running: '运行中',
      idle: '空闲',
      waiting_gpu: '已准备，等待GPU空闲',
      downloading: '正在准备模型',
      not_configured: '尚未配置',
      stopped: '已停止',
    },
  },
}
const sortingTexts = {
  en: {
    target: 'Active target',
    bin: 'Destination bin',
    arms: 'Both arms needed',
    yes: 'Yes',
    no: 'No',
    reply: 'Latest Sol response',
    paused: 'Paused',
    replayed: 'Reconstructed prompt from the previous trial',
    sent: 'Latest prompt used by the low-level policy',
  },
  zh: {
    target: '当前目标',
    bin: '目标筐',
    arms: '需要双臂',
    yes: '是',
    no: '否',
    reply: 'Sol 最新返回',
    paused: '已暂停',
    replayed: '上轮试验的提示词（由存档重建）',
    sent: '低层模型实际使用的最近一条提示词',
  },
  ja: {
    target: '現在の対象',
    bin: '仕分け先',
    arms: '両腕が必要',
    yes: 'はい',
    no: 'いいえ',
    reply: 'Sol の最新応答',
    paused: '一時停止',
    replayed: '前回の記録から再構成したプロンプト',
    sent: '動作モデルが直近の推論で使用したプロンプト',
  },
}
function seconds(value?: number | null) {
  return typeof value === 'number' ? `${value.toFixed(2)}s` : '—'
}

type Props = {
  language: string
  open: boolean
  inferencePrompt: string | null
  runtimeMode: string
  controls?: ReactNode
  currentTask: string | null
  fields: ReactNode
  inspect: () => void
  live: boolean
}
export function HighLevelPanel({
  language,
  open,
  inferencePrompt,
  runtimeMode,
  controls,
  currentTask,
  fields,
  inspect,
  live,
}: Props) {
  const ja = language === 'ja'
  const [filter, setFilter] = useState('all')
  const t = texts[language as keyof typeof texts] ?? texts.en
  const ui = (en: string, ja: string) => (language === 'ja' ? ja : en)
  const checkpoint = ui('checkpoint', 'チェックポイント')

  const reasonLabel = (reason?: string | null) => {
    if (!reason || reason === 'applied' || reason === 'awaiting_application') return '—'
    if (reason === 'api_deadline') return t.api_over_deadline
    if (reason === 'superseded') return t.superseded_by_newer_reply
    if (reason === 'episode_reset' || reason === 'episode_idle') return t.episode_reset_or_closed
    const label = t[reason as keyof typeof t]
    return typeof label === 'string' ? label : reason
  }
  const [snapshot, setSnapshot] = useState<Snapshot>({})
  const [networkError, setNetworkError] = useState(false)
  const [now, setNow] = useState(Date.now() / 1000)
  useEffect(() => {
    if (!open) return
    setSnapshot({})
    setFilter('all')
    setNetworkError(false)
    let active = true
    let busy = false
    let controller: AbortController
    const poll = async () => {
      if (busy) return
      busy = true
      controller = new AbortController()
      const timeout = window.setTimeout(() => controller.abort(), 5000)
      try {
        const response = await fetch(`${apiBase}/api/high-level/status`, {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error('status unavailable')
        const value = await response.json()
        if (active) {
          setSnapshot(value)
          setNetworkError(false)
          setNow(Date.now() / 1000)
        }
      } catch {
        if (active) setNetworkError(true)
      } finally {
        clearTimeout(timeout)
        busy = false
      }
    }
    void poll()
    const timer = window.setInterval(() => {
      setNow(Date.now() / 1000)
      void poll()
    }, 1000)
    return () => {
      active = false
      controller.abort()
      window.clearInterval(timer)
    }
  }, [open])
  const sorting = snapshot.sorting
  const labels = sortingTexts[language as keyof typeof sortingTexts] ?? sortingTexts.en
  if (!open) return null
  const prompt = (
    <PolicyInput
      live={live}
      ja={ja}
      value={sorting?.prompt || inferencePrompt}
      archived={!!sorting?.prompt && sorting.prompt_replayed}
      more={inspect}
    />
  )
  const alerts = (
    <>
      {networkError && (
        <p className="im-alert" role="alert">
          {t.unavailable}
        </p>
      )}
      {snapshot.error && (
        <p className="im-alert" role="alert">
          {snapshot.error}
        </p>
      )}
    </>
  )
  if (snapshot.manual_conditioning) {
    const manual = snapshot.manual_conditioning
    return (
      <>
        {alerts}
        <section className="im-block">
          <Heading icon="manual" title={ui('Manual task', '手動タスク')}>
            <small>
              58-repo · {checkpoint} {snapshot.checkpoint_step ?? '—'}
            </small>
          </Heading>
          <dl className="im-fields">
            <div>
              <dt>{t.task}</dt>
              <dd>{manual.current_task || ui('No override', '指定なし')}</dd>
            </div>
            <div>
              <dt>Mistake</dt>
              <dd>{manual.mistake}</dd>
            </div>
          </dl>
        </section>
        {prompt}
        {fields}
      </>
    )
  }
  const age = snapshot.observation_unix ? Math.max(0, now - snapshot.observation_unix) : null
  // The monitor's top-level applied flag describes the retained task, not the last reply.
  const history = snapshot.recent_results ?? []
  const latest = history[history.length - 1]
  const idle = snapshot.binary_current_task && runtimeMode === 'waiting' && !snapshot.inflight
  const outcome = (row: Result) =>
    row.status === 'error'
      ? t.failed
      : row.applied === true
        ? t.applied
        : row.applied === false
          ? t.ignored
          : t.pendingDecision
  const returnedTime = (unix?: number | null) => {
    if (!unix) return '—'
    const date = new Date(unix * 1000)
    return date.toDateString() === new Date(now * 1000).toDateString()
      ? date.toLocaleTimeString()
      : date.toLocaleString()
  }
  const previous = snapshot.result_from_previous_episode || (idle && !!latest)
  const displayStatus = previous
    ? ui('Previous episode', '前回の記録')
    : idle
      ? t.modes.idle
      : sorting && snapshot.status === 'paused'
        ? labels.paused
        : (t.modes[snapshot.status as keyof typeof t.modes] ?? snapshot.status ?? t.none)
  const configured = !!(
    sorting ||
    history.length ||
    snapshot.current_task ||
    snapshot.task_only ||
    snapshot.binary_current_task ||
    snapshot.enabled ||
    (snapshot.status && snapshot.status !== 'not_configured')
  )
  if (!configured)
    return (
      <>
        {currentTask && (
          <section className="im-block">
            <Heading title={t.task} icon="manual" />
            <p className="im-task">{currentTask}</p>
          </section>
        )}
        {fields}
        {prompt}
        {live && alerts}
        {!networkError && (
          <section className="im-dormant">
            <PilotIcon name="inference" />
            <div>
              <b>{ui('Sol planner', 'Sol 上位モデル')}</b>
              <p>
                {snapshot.status === 'not_configured'
                  ? ui(
                      'This runtime does not use Sol for task selection.',
                      'この構成ではタスクの選択に Sol を使用しません。',
                    )
                  : ui('Checking Sol status…', 'Sol の状態を確認中…')}
              </p>
            </div>
            {snapshot.status && <span className="im-tag">{displayStatus}</span>}
          </section>
        )}
      </>
    )
  const showHistory = history.slice(-20).reverse()
  const filtered = showHistory.filter(
    (row) =>
      filter === 'all' || (filter === 'used' ? row.applied === true : row.applied === false || row.status === 'error'),
  )
  const latency = (r: Result) => r.api_latency_seconds ?? r.latency_seconds
  const maxTime = Math.max(0.001, ...showHistory.map((row) => row.end_to_end_seconds ?? latency(row) ?? 0))
  const badge = (row: Result) =>
    row.status === 'error' ? 'error' : row.applied === true ? 'ok' : row.applied === false ? 'skip' : 'wait'
  return (
    <>
      {alerts}
      <section className="im-block">
        <Heading icon="inference" title={snapshot.model || 'Sol'}>
          <span
            className="im-tag"
            data-kind={networkError ? 'error' : previous ? 'skip' : snapshot.status === 'running' ? 'ok' : ''}
          >
            {networkError ? ui('Last known', '最終受信') : displayStatus}
          </span>
        </Heading>
        {(snapshot.checkpoint_step != null || snapshot.service_tier) && (
          <p className="im-sub">
            {[
              snapshot.checkpoint_step != null ? checkpoint + ' ' + snapshot.checkpoint_step : null,
              snapshot.service_tier,
            ]
              .filter(Boolean)
              .join(' · ')}
          </p>
        )}
        {!sorting && !snapshot.task_only && controls}
        {previous && (
          <p className="im-alert prior">
            {t.previous}
            {snapshot.observation_unix && ' · ' + returnedTime(snapshot.observation_unix)}
          </p>
        )}
        {sorting ? (
          <>
            <dl className="im-fields">
              <div>
                <dt>{labels.target}</dt>
                <dd>{sorting.target_zh || sorting.target || '—'}</dd>
              </div>
              <div>
                <dt>{labels.bin}</dt>
                <dd>{sorting.destination_bin || '—'}</dd>
              </div>
              <div>
                <dt>{labels.arms}</dt>
                <dd>{sorting.two_arms == null ? '—' : sorting.two_arms ? labels.yes : labels.no}</dd>
              </div>
            </dl>
            {sorting.error && (
              <p className="im-alert" role="alert">
                {sorting.error}
              </p>
            )}
            <details className="im-expand">
              <summary>{labels.reply}</summary>
              <pre className="im-code">{sorting.result ? JSON.stringify(sorting.result, null, 2) : t.none}</pre>
            </details>
          </>
        ) : (
          <>
            <div className="im-goal">
              <small>{previous ? ui('Previous task', '前回のタスク') : t.task}</small>
              <p className="im-task">{snapshot.current_task || t.none}</p>
            </div>
            {snapshot.task_only && snapshot.mistake != null && <p>Mistake · {snapshot.mistake}</p>}
            {!snapshot.binary_current_task && !snapshot.task_only && (
              <dl className="im-fields">
                <div>
                  <dt>{t.bottle}</dt>
                  <dd>{snapshot.bottle_description || t.empty}</dd>
                </div>
                <div>
                  <dt>{t.memory}</dt>
                  <dd>{snapshot.memory || t.empty}</dd>
                </div>
              </dl>
            )}
          </>
        )}
      </section>
      {prompt}
      <section className="im-block">
        <Heading icon="actions" title={ui('Sol requests', 'Sol リクエスト')}>
          {latest && (
            <span className="im-tag" data-kind={badge(latest)}>
              #{latest.seq} · {outcome(latest)}
            </span>
          )}
        </Heading>
        <dl className="im-metrics">
          <div>
            <dt>{t.apiLatency}</dt>
            <dd>
              {seconds(
                sorting
                  ? snapshot.api_latency_seconds
                  : latest
                    ? latency(latest)
                    : (snapshot.api_latency_seconds ?? snapshot.latency_seconds),
              )}
            </dd>
          </div>
          {sorting ? (
            snapshot.applied != null && (
              <div>
                <dt>{t.result}</dt>
                <dd>{snapshot.applied ? t.applied : t.ignored}</dd>
              </div>
            )
          ) : (
            <>
              <div>
                <dt>{t.endToEnd}</dt>
                <dd>{seconds(latest ? latest.end_to_end_seconds : snapshot.end_to_end_seconds)}</dd>
              </div>
              {!previous && (
                <div>
                  <dt>{t.age}</dt>
                  <dd>{age == null ? '—' : age.toFixed(1) + 's'}</dd>
                </div>
              )}
              <div>
                <dt>{t.interval}</dt>
                <dd>{seconds(snapshot.request_interval_seconds)}</dd>
              </div>
              <div>
                <dt>{t.pending}</dt>
                <dd>{snapshot.inflight ?? 0}</dd>
              </div>
              <div>
                <dt>
                  {t.discarded}
                  {snapshot.binary_current_task ? ' (20)' : ''}
                </dt>
                <dd>{snapshot.discarded ?? 0}</dd>
              </div>
            </>
          )}
        </dl>
        <p className="im-sub">
          {snapshot.inflight
            ? '#' +
              (snapshot.active_request_seq ?? '—') +
              ' · ' +
              t.elapsed +
              ' ' +
              (snapshot.request_started_unix ? Math.max(0, now - snapshot.request_started_unix).toFixed(1) + 's' : '—')
            : t.noRequest}
        </p>
        {history.length > 0 && (
          <>
            <div className="im-history-bar">
              <small>{t.recent}</small>
              <select
                aria-label={ui('Filter requests', 'リクエストを絞り込む')}
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              >
                <option value="all">{ui('All results', 'すべて')}</option>
                <option value="used">{t.applied}</option>
                <option value="other">
                  {t.ignored} / {t.failed}
                </option>
              </select>
            </div>
            {filtered.length === 0 && (
              <p className="im-sub">{ui('No matching requests', '該当するリクエストはありません')}</p>
            )}
            {filtered.map((row) => (
              <details key={row.id ?? row.seq} className="im-result">
                <summary>
                  <b>#{row.seq}</b>
                  <time>{returnedTime(row.returned_unix)}</time>
                  <span className="im-bar">
                    <i
                      style={{
                        width: Math.min(100, (100 * (row.end_to_end_seconds ?? latency(row) ?? 0)) / maxTime) + '%',
                      }}
                    />
                  </span>
                  <span>{seconds(row.end_to_end_seconds ?? latency(row))}</span>
                  <span className="im-tag" data-kind={badge(row)}>
                    {outcome(row)}
                  </span>
                  <PilotIcon name="chevron" />
                </summary>
                <p>
                  {t.apiLatency} {seconds(latency(row))} · {t.endToEnd} {seconds(row.end_to_end_seconds)}
                </p>
                {reasonLabel(row.reason) !== '—' && (
                  <p>
                    {t.discardReason} · {reasonLabel(row.reason)}
                  </p>
                )}
                {row.error && <p className="im-alert">{row.error}</p>}
                {sorting ? (
                  row.prediction && <pre className="im-code">{JSON.stringify(row.prediction, null, 2)}</pre>
                ) : (
                  <>
                    <p>{row.current_task}</p>
                    {!snapshot.binary_current_task && !snapshot.task_only && (
                      <>
                        <p>
                          {t.bottle} · {row.bottle_description || t.empty}
                        </p>
                        <p>
                          {t.memory} · {row.memory || t.empty}
                        </p>
                      </>
                    )}
                  </>
                )}
              </details>
            ))}
          </>
        )}
      </section>
      {fields}
    </>
  )
}
