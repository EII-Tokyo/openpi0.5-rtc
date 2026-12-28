import { PilotIcon } from './PilotIcon'
import { useEffect, useRef, useState } from 'react'
import { apiBase, wsBase } from '../services/api'
import { AppLanguage, translations } from '../i18n'

const CAMERAS = [
  { key: 'cam_high', labelKey: 'high' },
  { key: 'cam_low', labelKey: 'low' },
  { key: 'cam_left_wrist', labelKey: 'leftWrist' },
  { key: 'cam_right_wrist', labelKey: 'rightWrist' },
] as const

type Props = {
  changeLayout: (v: 'quad' | 'focus' | null) => void
  localOverride: boolean
  layoutOnline: boolean
  cameraFrames: Record<string, string>
  language: AppLanguage
  cameraView: 'focus' | 'quad'
}

type FrameStats = { width: number; height: number; received: number; fps: number; ageMs: number | null; decodeMs: number; p50: number | null; p95: number | null }
type Sample = { times: number[]; ages: number[]; decodes: number[]; received: number; width: number; height: number }
const quantile = (values: number[], q: number) => values.length ? [...values].sort((a,b) => a-b)[Math.floor((values.length-1)*q)] : null

export function CameraGrid({
  language,
  cameraView,
  cameraFrames, changeLayout, localOverride, layoutOnline,
}: Props) {
  const t = translations[language]
  const canvasRefs = useRef<Record<string, HTMLCanvasElement | null>>({})
  const primaryCamera = 'cam_high'
  const [isGoPro, setIsGoPro] = useState(false)
  const [modelView, setModelView] = useState(true)
  const modelViewRef = useRef(true) // Preview toggle must never reopen the camera stream.
  const highLabels = language === 'ja' ? ['モデル', '全景'] : ['Model', 'Full']



  const [stats, setStats] = useState<Record<string, FrameStats>>({})
  const [previewStatus, setPreviewStatus] = useState<'connecting' | 'reconnecting' | 'error' | null>('connecting')
  const [previewDetail, setPreviewDetail] = useState('')
  const [lastJpegArrival, setLastJpegArrival] = useState(0)
  const [jpegActive, setJpegActive] = useState(false)
  const previewText = {
    connecting: language === 'ja' ? 'カメラ映像に接続中…' : 'Connecting lossless PNG preview…',
    reconnecting: language === 'ja' ? 'カメラ映像に再接続中…' : 'PNG preview reconnecting…',
    error: language === 'ja' ? 'カメラ映像を表示できません。' : 'Could not display the camera preview.',
  }
  useEffect(() => {
    let active = true
    let socket: WebSocket | null = null
    let retry: number | undefined
    let clockOffset: number | null = null
    let clockRtt = Infinity
    const samples: Record<string, Sample> = {}
    const calibrate = async () => {
      for (let i = 0; i < 5 && active; i++) {
        try {
          const start = Date.now()
          const response = await fetch(`${apiBase}/api/cameras/preview-metrics`, {cache:'no-store'})
          if (!response.ok) return
          const data = await response.json()
          const end = Date.now()
          if (end-start < clockRtt) { clockRtt=end-start; clockOffset=data.server_unix*1000-(start+end)/2 }
        } catch { return }
      }
    }
    const connect = () => {
      if (!active) return
      const ws = new WebSocket(`${wsBase}/ws/cameras`)
      ws.binaryType = 'arraybuffer'
      socket = ws
      ws.onmessage = async event => {
        if (!active || socket !== ws) return
        try {
          if (!(event.data instanceof ArrayBuffer)) throw new Error('Expected binary PNG preview')
          const packet: ArrayBuffer = event.data
          const size = new DataView(packet).getUint32(0)
          if (size > 16384 || size+4 > packet.byteLength) throw new Error('Invalid preview header')
          const header = JSON.parse(new TextDecoder().decode(new Uint8Array(packet,4,size)))
          if (header.codec !== 'png' || header.cameras.length !== 4) throw new Error('Expected four lossless cameras')
          let offset = 4+size
          const draws = header.cameras.map((frame: {name: string; bytes: number; width: number; height: number; received_unix: number; source_topic?: string}) => {
            if (!CAMERAS.some(c => c.key === frame.name) || frame.width !== 640 || frame.height !== 480 || frame.bytes <= 0 || offset+frame.bytes > packet.byteLength) throw new Error('Invalid PNG camera frame')
            const blob = new Blob([new Uint8Array(packet,offset,frame.bytes)], {type:'image/png'})
            offset += frame.bytes
            return (async () => {
              const started = performance.now()
              const bitmap = await createImageBitmap(blob)
              try {
                if (!active || socket !== ws) return
                const canvas = canvasRefs.current[frame.name]
                const context = canvas?.getContext('2d')
                if (!canvas || !context) return
                if (bitmap.width !== 640 || bitmap.height !== 480) throw new Error('PNG dimensions changed')
                // The live web bridge sends the entire 1920×1080 GoPro image squeezed into
                // 640×480. Map the model's original x=412..1491 interval before drawing.
                // This is a display transform only. Ordinary cameras and recordings stay untouched.
                const high = frame.name === primaryCamera && frame.source_topic === '/cam_high_gopro'
                if (frame.name === primaryCamera) setIsGoPro(high)
                const crop = high && modelViewRef.current
                const width = crop ? 480 : 640
                const height = high && !crop ? 360 : 480
                if (canvas.width !== width) canvas.width = width
                if (canvas.height !== height) canvas.height = height
                if (crop) {
                  context.drawImage(bitmap, bitmap.width * 412 / 1920, 0,
                    bitmap.width * 1080 / 1920, bitmap.height, 0, 0, width, height)
                } else {
                  context.drawImage(bitmap, 0, 0, width, height)
                }
                canvas.dataset.view = crop ? 'gopro-high-1080p-x412-v1' : 'full'

                const now = Date.now()
                const sample = samples[frame.name] ?? {times:[],ages:[],decodes:[],received:0,width:640,height:480}
                sample.times.push(now);sample.times=sample.times.slice(-120)
                sample.decodes.push(performance.now()-started);sample.decodes=sample.decodes.slice(-120)
                if (clockOffset !== null) { sample.ages.push(Math.max(0,now+clockOffset-frame.received_unix*1000));sample.ages=sample.ages.slice(-120) }
                sample.received=frame.received_unix;samples[frame.name]=sample
              } finally { bitmap.close() }
            })()
          })
          if (offset !== packet.byteLength) throw new Error('Unexpected preview payload bytes')
          await Promise.all(draws)
          if (active && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({type:'ack',sequence:header.sequence}))
            setPreviewStatus(null)
            setPreviewDetail('')
          }
        } catch (error) {
          if (active) {
            setPreviewDetail(String(error))
            setPreviewStatus('error')
          }
          ws.close()
        }
      }
      ws.onclose = () => { if (active) { setPreviewStatus('reconnecting');retry=window.setTimeout(connect,1000) } }
      ws.onerror = () => ws.close()
    }
    void calibrate();connect()
    const clockTimer = window.setInterval(() => { clockRtt=Infinity;void calibrate() },10000)
    const timer = window.setInterval(() => {
      const next: Record<string, FrameStats> = {}
      for (const [name,s] of Object.entries(samples)) {
        const span = s.times[s.times.length-1]-s.times[0]
        next[name]={width:s.width,height:s.height,received:s.received,
          fps: Date.now()-s.times[s.times.length-1]>2000 ? 0 : span>0 ? (s.times.length-1)*1000/span : 0,
          ageMs:s.ages.length ? s.ages[s.ages.length-1] : null,
          decodeMs:quantile(s.decodes,.5) ?? 0,p50:quantile(s.ages,.5),p95:quantile(s.ages,.95)}
      }
      if (active) setStats(next)
    },500)
    return () => { active=false;window.clearInterval(timer);window.clearInterval(clockTimer);window.clearTimeout(retry);socket?.close() }
  }, [])

  // Earlier runtime branches carry JPEG previews in the realtime state socket.
  useEffect(() => {
    if (!previewStatus || !cameraFrames) return
    const frames = Object.entries(cameraFrames).filter(([name, jpeg]) => canvasRefs.current[name] && jpeg)
    if (!frames.length) return
    setLastJpegArrival(Date.now())
    setJpegActive(true)
    let active = true
    for (const [name, jpeg] of frames) {
      const image = new Image()
      image.onload = () => {
        const canvas = canvasRefs.current[name]
        if (!active || !canvas) return
        if (canvas.width !== image.naturalWidth) canvas.width = image.naturalWidth
        if (canvas.height !== image.naturalHeight) canvas.height = image.naturalHeight
        canvas.getContext('2d')?.drawImage(image, 0, 0)
      }
      image.src = `data:image/jpeg;base64,${jpeg}`
    }
    return () => { active = false }
  }, [cameraFrames, cameraView, previewStatus])

  useEffect(() => {
    if (!jpegActive) return
    const timer = window.setTimeout(() => setJpegActive(false), Math.max(0, 2000 - (Date.now() - lastJpegArrival)))
    return () => window.clearTimeout(timer)
  }, [jpegActive, lastJpegArrival])

  const showingJpeg = previewStatus !== null && jpegActive

  const bindCanvas = (name: string) => (element: HTMLCanvasElement | null) => {
    canvasRefs.current[name] = element
  }

  const ja = language === 'ja'
  const [enlarged, zoom] = useState<string | null>(null)
  const live = (name: string) => showingJpeg ? !!cameraFrames?.[name] : !previewStatus && (stats[name]?.fps ?? 0) > 0
  const connected = CAMERAS.filter(camera => live(camera.key)).length
  const renderCamera = (camera: typeof CAMERAS[number]) => {
    const name = camera.key
    const label = t[camera.labelKey]
    const selected = enlarged === name
    const high = name === primaryCamera
    const sample = stats[name]
    return <article key={name} className="feed" hidden={!!enlarged && !selected} data-live={live(name)}>
      <div className="feed-bar">
        <span className="feed-name">{label}</span>
        {high && isGoPro && !showingJpeg && <div className="feed-toggle" role="group" aria-label="GoPro">
          {highLabels.map((text,i) => <button type="button" key={i} aria-pressed={modelView === (i === 0)}
            title={i === 0 ? 'GoPro · 1080 × 1080 · x = 412' : 'GoPro · 1920 × 1080'}
            onClick={() => { modelViewRef.current = i === 0; setModelView(i === 0) }}>{text}</button>)}
        </div>}
        <small title={sample?.p50 != null && !showingJpeg ? `P50 ${Math.round(sample.p50)} ms · P95 ${Math.round(sample.p95 ?? 0)} ms` : undefined}>
          {!live(name) ? (ja ? '受信待ち' : 'Waiting') : showingJpeg ? 'JPEG' : `${sample.fps.toFixed(1)} fps`}
        </small>
        <button type="button" className="station-icon" aria-pressed={selected}
          title={(selected ? (ja ? '縮小' : 'Restore') : (ja ? '拡大' : 'Expand')) + ' · ' + label}
          onClick={() => zoom(selected ? null : name)}><PilotIcon name={selected ? 'close' : 'expand'}/></button>
      </div>
      <div className="feed-image">
        <canvas ref={bindCanvas(name)} className="camera-feed-canvas" aria-label={label}
          data-preview-codec={showingJpeg ? 'jpeg' : 'png'} data-preview-fps={sample?.fps}
          data-preview-p50-ms={sample?.p50} data-preview-p95-ms={sample?.p95} data-preview-decode-ms={sample?.decodeMs}/>
        {!live(name) && <span><PilotIcon name="camera"/>{ja ? 'ライブ映像なし' : 'No live feed'}</span>}
      </div>
    </article>
  }
  return <section className="feeds" aria-label={ja ? 'カメラ' : 'Cameras'}>
    <div className="feed-heading">
      <h2>{ja ? 'カメラ' : 'Cameras'}</h2>
      <span className="feed-count" data-ready={connected === CAMERAS.length}>{connected}/{CAMERAS.length}</span>
      {previewStatus && !showingJpeg && <small role="status" title={previewDetail}>{previewText[previewStatus]}</small>}
      <div className="feed-layout">
        {localOverride && layoutOnline && <button type="button" className="station-icon" title={ja ? '共通設定に戻す' : 'Use station layout'}
          onClick={() => { zoom(null); changeLayout(null) }}><PilotIcon name="refresh"/></button>}
        <div className="feed-toggle" role="group" aria-label={ja ? 'このタブの表示' : 'Layout in this tab'}>
          {(['quad','focus'] as const).map(view => <button type="button" key={view} aria-pressed={!enlarged && cameraView === view}
            onClick={() => { zoom(null); changeLayout(view) }}>
            <PilotIcon name={view}/>{view === 'quad' ? t.cameraQuad : t.cameraFocus}</button>)}
        </div>
      </div>
    </div>
    <div className="feed-matrix" data-layout={enlarged ? 'one' : cameraView}>
      {CAMERAS.map(renderCamera)}
    </div>
  </section>
}
