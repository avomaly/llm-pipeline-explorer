import React, { useState, useEffect } from 'react'
import { fetchAttention } from '../api/client'
import Plotly3D from './Plotly3D'
import VivaNotes from './VivaNotes'
import { Eye, Play, RefreshCw } from 'lucide-react'

export default function Stage5Attention({ activeModel, activePrompt }) {
  const [prompt, setPrompt] = useState(activePrompt || "The animal didn't cross the street because it was too tired.")
  const [layer, setLayer] = useState(5)
  const [head, setHead] = useState(2)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    handleRun()
  }, [activeModel, layer, head])

  useEffect(() => {
    if (activePrompt) {
      setPrompt(activePrompt)
    }
  }, [activePrompt])

  const handleRun = async () => {
    if (!prompt.trim()) return
    setLoading(true)
    try {
      const res = await fetchAttention({
        model_id: activeModel,
        text: prompt,
        layer: layer,
        head: head
      })
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const getAttention3DData = () => {
    if (!data?.matrix) return []
    const n = data.tokens.length
    return [{
      z: data.matrix,
      x: data.tokens.map((_, i) => i),
      y: data.tokens.map((_, i) => i),
      type: 'surface',
      colorscale: 'Magma',
      colorbar: { title: 'Attention Weight' }
    }]
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>👁️ Stage 5: Multi-Head Self-Attention in 3D</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Each token generates a <strong>Query</strong> ($Q$), matches it against all <strong>Keys</strong> ($K$), and weights <strong>Values</strong> ($V$) via scaled dot-product: <code>softmax(QK^T / √d_k)V</code>.
        </p>
      </div>

      {/* Input & Controls */}
      <div className="glass-card p-5 space-y-4">
        <div>
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">Prompt Sequence</label>
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full mt-1.5 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white font-mono"
          />
        </div>

        <div className="grid grid-cols-2 md:grid-cols-3 gap-4 items-center">
          <div>
            <label className="text-xs text-slate-400">Layer: {layer} (of {data?.n_layers || 6})</label>
            <input
              type="range"
              min="0"
              max={(data?.n_layers || 6) - 1}
              value={layer}
              onChange={(e) => setLayer(parseInt(e.target.value))}
              className="w-full mt-1 accent-indigo-500 cursor-pointer"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400">Head: {head} (of {data?.n_heads || 12})</label>
            <input
              type="range"
              min="0"
              max={(data?.n_heads || 12) - 1}
              value={head}
              onChange={(e) => setHead(parseInt(e.target.value))}
              className="w-full mt-1 accent-indigo-500 cursor-pointer"
            />
          </div>
          <div className="flex justify-end">
            <button
              onClick={handleRun}
              disabled={loading}
              className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-semibold text-white flex items-center gap-2"
            >
              {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
              <span>Extract Attention</span>
            </button>
          </div>
        </div>
      </div>

      {/* 3D Attention Landscape */}
      {data && (
        <div className="glass-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-200">
              3D Attention Landscape: Layer {data.layer}, Head {data.head}
            </h3>
            <span className="text-xs text-slate-400">
              Causal Masking (Lower Triangular)
            </span>
          </div>
          <Plotly3D
            data={getAttention3DData()}
            layout={{
              scene: {
                xaxis: {
                  title: 'Query (Row)',
                  tickmode: 'array',
                  tickvals: data.tokens.map((_, i) => i),
                  ticktext: data.tokens
                },
                yaxis: {
                  title: 'Key (Col)',
                  tickmode: 'array',
                  tickvals: data.tokens.map((_, i) => i),
                  ticktext: data.tokens
                },
                zaxis: { title: 'Weight (0 to 1)', range: [0, 1] }
              }
            }}
          />
        </div>
      )}

      {/* Viva Notes */}
      <VivaNotes title="Explain This: Why Scaled Dot-Product & Causal Masks? (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Why divide by √d_k? (High-yield viva trap):</strong> Dot products of d_k-dimensional random vectors scale with variance d_k. For large dimensions, large dot products push the Softmax function into flat saturation zones where gradients vanish. Dividing by √d_k preserves unit variance.
          </p>
          <p>
            • <strong>Causal Mask:</strong> Autoregressive decoders set future token keys to -infinity (masked), guaranteeing that probability of attending to future tokens is strictly 0.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
