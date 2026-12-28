import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { Preview } from './Preview'
import './styles.css'
import './mobile.css'
import './desktop.css'
import './pilot-theme.css'
import './studio.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  new URLSearchParams(window.location.search).get('preview') === 'cameras' ? <Preview /> : <App />
)
