import { useEffect, useState } from 'react'

type Checkpoint = { run: string; step: string; model: string; path: string }

let checkpoint: Checkpoint | null = null
let interval: number | undefined
let pending = false
const subscribers = new Set<(value: Checkpoint | null) => void>()

async function readCheckpoint() {
  if (pending) return
  pending = true
  let next: Checkpoint | null = null
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}runtime-state/active-checkpoint.json`, {
      cache: 'no-store',
    })
    if (response.ok) {
      const data = await response.json()
      if (data.checkpoint && ['run', 'step', 'model', 'path'].every(key => typeof data.checkpoint[key] === 'string')) {
        next = data.checkpoint
      }
    }
  } catch {
    // The panel also works when reviewing a checkout without a live controller.
  } finally {
    pending = false
  }
  if (JSON.stringify(checkpoint) === JSON.stringify(next)) return
  checkpoint = next
  subscribers.forEach(subscriber => subscriber(next))
}

export function useActiveCheckpoint() {
  const [active, setActive] = useState(checkpoint)
  useEffect(() => {
    setActive(checkpoint)
    subscribers.add(setActive)
    if (interval === undefined) {
      void readCheckpoint()
      interval = window.setInterval(() => void readCheckpoint(), 3000)
    }
    return () => {
      subscribers.delete(setActive)
      if (!subscribers.size) {
        window.clearInterval(interval)
        interval = undefined
      }
    }
  }, [])

  return active
}

export function ActiveCheckpoint({ language }: { language?: string }) {
  const active = useActiveCheckpoint()
  const label = language === 'ja' ? '使用中のチェックポイント'
    : language === 'zh' ? '当前 Checkpoint' : 'Active checkpoint'
  const unavailable = language === 'ja' ? '未接続' : language === 'zh' ? '未连接' : 'Unavailable'
  return <div data-active-checkpoint aria-label={label} title={active?.path}>
    <span>{label}</span>
    {active ? <>
      <strong>{language === 'ja' ? `${active.step} ステップ` : `Step ${active.step}`}</strong>
      <code>{active.run || active.model || active.path}</code>
    </> : <strong>{unavailable}</strong>}
  </div>
}
