import { useEffect, useRef, type ReactNode } from 'react'
import { PilotIcon, type PilotIconName } from './components/PilotIcon'
import './inference-monitor.css'

type MonitorItem<T> = { key: T; title: string; short?: string; icon: PilotIconName; dirty?: boolean; wide?: boolean }
export function MonitorDrawer<View extends string>({
  id,
  icon,
  title,
  status,
  items,
  open,
  onClose,
  language,
  view,
  setView,
  requestedView,
  children,
}: {
  id: string
  icon: PilotIconName
  title: string
  status?: ReactNode
  items: MonitorItem<View>[]
  open: boolean
  onClose: () => void
  language: string
  view: View
  setView: (view: View) => void
  requestedView: View
  children: (select: (next: View) => void) => ReactNode
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const content = useRef<HTMLDivElement>(null)
  const tabs = useRef<HTMLDivElement>(null)
  const ja = language === 'ja'
  const views = items.map((item) => item.key)
  useEffect(() => {
    const el = dialog.current
    if (!el) return
    if (open) {
      setView(requestedView)
      if (!el.open) el.showModal()
      content.current?.scrollTo(0, 0)
    } else if (el.open) el.close()
  }, [open, requestedView])
  useEffect(() => {
    content.current?.scrollTo(0, 0)
  }, [view])
  // Keep tab focus inside the modal. No tab changes dispatch robot commands.
  function select(next: View) {
    setView(next)
    tabs.current?.querySelectorAll('button')[views.indexOf(next)]?.focus({ preventScroll: true })
  }
  return (
    <dialog
      ref={dialog}
      id={id}
      className={'im' + (items.find((item) => item.key === view)?.wide ? ' im-wide' : '')}
      aria-labelledby={id + '-title'}
      onCancel={(e) => {
        e.preventDefault()
        onClose()
      }}
      onClick={(e) => {
        if (e.target !== e.currentTarget) return
        const box = e.currentTarget.getBoundingClientRect()
        if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) onClose()
      }}
    >
      <header className="im-head">
        <div className="im-heading">
          <h2 id={id + '-title'}>
            <span>
              <PilotIcon name={icon} />
            </span>
            {title}
          </h2>
          {status}
          <button
            type="button"
            className="im-close"
            onClick={onClose}
            aria-label={ja ? title + 'を閉じる' : 'Close ' + title}
          >
            <PilotIcon name="close" />
          </button>
        </div>
        <div
          className="im-tabs"
          role="tablist"
          aria-label={title}
          ref={tabs}
          onKeyDown={(e) => {
            const i = views.indexOf(view)
            const next = (
              {
                ArrowRight: (i + 1) % views.length,
                ArrowLeft: (i + views.length - 1) % views.length,
                Home: 0,
                End: views.length - 1,
              } as Record<string, number>
            )[e.key]
            if (typeof next === 'number') {
              e.preventDefault()
              select(views[next])
            }
          }}
        >
          {views.map((v, i) => (
            <button
              type="button"
              key={v}
              id={'im-tab-' + v}
              role="tab"
              aria-controls={'im-' + v}
              aria-selected={v === view}
              tabIndex={v === view ? 0 : -1}
              onClick={() => select(v)}
              aria-label={items[i].title}
            >
              <PilotIcon name={items[i].icon} />
              <span>{items[i].title}</span>
              <span>{items[i].short ?? items[i].title}</span>
              {items[i].dirty && <i title={ja ? '未保存' : 'Unsaved changes'} />}
            </button>
          ))}
        </div>
      </header>
      <div className="im-scroll" ref={content}>
        {children(select)}
      </div>
    </dialog>
  )
}
