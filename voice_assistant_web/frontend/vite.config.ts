import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api/value-monitor': { target: 'http://127.0.0.1:8095', changeOrigin: false },
    },
    host: '0.0.0.0',
    port: 80,
  },
  preview: {
    host: '0.0.0.0',
    port: 80,
  },
})
