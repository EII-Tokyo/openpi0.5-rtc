import { useEffect, useRef, useState } from 'react'
import { apiBase } from './services/api'

export type MotorReadHealth = { count: number | null; severity?: 'warning' | 'error' }

type Incident = { at: number; count: number; gap_ms: number | null }
type Arm = { total:number; consecutive:number; fault:string|null; last_valid:number|null; events:Incident[] }
type Snapshot = { started:number; updated:number; stopped:boolean; left:Arm; right:Arm }
const clock = (t:number) => new Date(t*1000).toLocaleTimeString('en-GB', {
  timeZone:'Asia/Tokyo', hour12:false, hour:'2-digit', minute:'2-digit', second:'2-digit',
}) + '.' + String(Math.floor(t*1000)%1000).padStart(3,'0')

export function MotorReads({ language, open, onClose, onHealth }: {
  language: string
  open: boolean
  onClose: () => void
  onHealth: (health: MotorReadHealth) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [data,setData] = useState<Snapshot|null>(null)
  const [status,setStatus] = useState<'live'|'past'|'empty'|'offline'|'loading'>('loading')
  useEffect(()=>{
    let disposed = false
    let timer:number
    let controller:AbortController
    async function refresh(){
      controller = new AbortController()
      const timeout = window.setTimeout(()=>controller.abort(),4000)
      try {
        const res = await fetch(apiBase+'/api/motor-reads',{cache:'no-store',signal:controller.signal})
        if(!res.ok) throw Error()
        const {snapshot:s,now} = await res.json()
        if(disposed) return
        setData(s)
        setStatus(!s?'empty':s.stopped || now-s.updated>3?'past':'live')
      } catch {
        if(!disposed) setStatus('offline')
      } finally {
        clearTimeout(timeout)
        if(!disposed) timer=window.setTimeout(refresh,1000)
      }
    }
    void refresh()
    return ()=>{disposed=true; controller.abort(); clearTimeout(timer)}
  },[])
  useEffect(() => {
    const element = dialog.current
    if (open && !element?.open) element?.showModal()
    else if (!open && element?.open) element.close()
  }, [open])
  const t = (en:string,ja:string)=>language==='ja'?ja:en
  const label = t('Read errors','読み取りエラー')
  const state = {live:t('Live','受信中'),past:t('Last snapshot · not live','最終記録（更新停止中）'),
    empty:t('No runtime data','データなし'),offline:t('Disconnected · not live','接続が切断されました'),loading:'…'}[status]
  const total = data ? data.left.total+data.right.total : 0
  const arms = ['left','right'] as const
  const name = (side:string)=>side==='left'?t('Left','左腕'):t('Right','右腕')
  const rows = data ? arms.flatMap(side=>data[side].events.map(e=>({...e,side}))).sort((a,b)=>b.at-a.at):[]
  const alert = Boolean(data && (data.left.fault || data.right.fault || data.left.consecutive || data.right.consecutive))
  const live = status === 'live'
  useEffect(() => {
    onHealth({
      count: live ? total : null,
      severity: live ? alert ? 'error' : total > 0 ? 'warning' : undefined : undefined,
    })
  }, [alert, live, onHealth, total])

  return <dialog ref={dialog} id="motor-read-diagnostics" aria-labelledby="reads-heading" className="reads-sheet"
    onClose={onClose} onKeyDown={e=>e.stopPropagation()}
    onClick={e=>{if(e.target===e.currentTarget) dialog.current?.close()}}>
      <div className="reads-body">
        <div className="reads-head"><h2 id="reads-heading">{label}</h2>
          <button type="button" aria-label={t('Close','閉じる')} onClick={()=>dialog.current?.close()}>
            <svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" style={{display:'block',pointerEvents:'none'}}>
              <path d="M5 5L15 15M15 5L5 15" />
            </svg>
          </button></div>
        <p>{state} {data && ' · '+clock(data.updated)+' JST'}</p>
        {data && <>
          <small>{t('Runtime started','起動時刻')} {new Date(data.started*1000).toLocaleString('sv-SE',{timeZone:'Asia/Tokyo'})} JST</small>
          <div className="reads-pair">{arms.map(side=>{
            const a=data[side]
            return <section key={side}><b>{name(side)}</b> · {t('Failures','失敗回数')}<strong>{a.total}</strong>
              {t('Consecutive','連続失敗')} {a.consecutive}<br/>
              {a.fault ? <b className="reads-fault">{t('Blocked','停止')} · {a.fault}</b>
                : <small>{t('Last valid','最後に読み取りに成功した時刻')}<br/>{a.last_valid?clock(a.last_valid):'—'}</small>}
            </section>
          })}</div>
          <b>{t('Recent read failures','直近の読み取りエラー')}</b>
          {rows.length ? <table><thead><tr><th>JST</th><th>{t('Arm','腕')}</th><th>{t('Misses','回数')}</th><th>{t('Valid gap','読み取りの中断時間')}</th></tr></thead>
          <tbody>{rows.map((e,i)=><tr key={e.side+e.at+i}><td>{clock(e.at)}</td><td>{name(e.side)}</td><td>{e.count}</td>
            <td>{e.gap_ms===null?t('No recovery','未復旧'):e.gap_ms.toFixed(2)+' ms'}</td></tr>)}</tbody></table>
            : <p>{t('No read errors.','読み取りエラーの記録はありません。')}</p>}
          <small>{t('Last 50 per arm. Gap = last valid read to recovery. Cutoff 50 ms.',
            '各アームの直近 50 件を表示します。中断時間は最後の正常な読み取りから復旧までの時間です。停止しきい値は 50 ms です。')}</small>
        </>}
      </div>
    </dialog>
}
