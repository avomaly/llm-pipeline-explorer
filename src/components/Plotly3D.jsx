import React, { useEffect, useRef } from 'react'

export default function Plotly3D({ data, layout, style, config }) {
  const containerRef = useRef(null)

  useEffect(() => {
    if (!containerRef.current) return

    const defaultLayout = {
      paper_bgcolor: '#0f172a',
      plot_bgcolor: '#0f172a',
      font: { color: '#e2e8f0', family: 'Inter, sans-serif' },
      scene: {
        xaxis: { backgroundcolor: '#1e293b', gridcolor: '#334155', color: '#94a3b8' },
        yaxis: { backgroundcolor: '#1e293b', gridcolor: '#334155', color: '#94a3b8' },
        zaxis: { backgroundcolor: '#1e293b', gridcolor: '#334155', color: '#94a3b8' },
      },
      margin: { l: 0, r: 0, b: 0, t: 40 },
      ...layout
    }

    const defaultConfig = {
      responsive: true,
      displayModeBar: true,
      modeBarButtonsToRemove: ['sendDataToCloud'],
      displaylogo: false,
      ...config
    }

    if (window.Plotly) {
      window.Plotly.newPlot(containerRef.current, data, defaultLayout, defaultConfig)
    }

    return () => {
      if (window.Plotly && containerRef.current) {
        window.Plotly.purge(containerRef.current)
      }
    }
  }, [data, layout, config])

  return <div ref={containerRef} style={{ width: '100%', height: '520px', ...style }} />
}
