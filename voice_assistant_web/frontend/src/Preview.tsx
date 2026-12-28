import { useState } from 'react'
import { CameraGrid } from './components/CameraGrid'

// Read-only camera preview. No controller, shortcuts, microphone or task API.
export function Preview() {
  const [view, change] = useState<'quad' | 'focus'>('quad')
  return <div className="app-shell studio103 only-preview">
    <header className="station-head">
      <h1><img src="/eii-logo.svg" alt="EII" width="80" />Pilot</h1>
      <span className="station-id">ALOHA <b>103</b></span>
      <span className="view-only">推理预览 · 只读</span>
    </header>
    <CameraGrid language="en" cameraView={view} changeLayout={value => change(value ?? 'quad')}
      localOverride={false} layoutOnline={false} cameraFrames={{}} />
  </div>
}
