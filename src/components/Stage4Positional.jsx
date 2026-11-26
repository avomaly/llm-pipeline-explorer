import React, { useState, useEffect } from 'react'
import { fetchPositional } from '../api/client'
import Plotly3D from './Plotly3D'
import VivaNotes from './VivaNotes'
import { Activity, Play, RefreshCw } from 'lucide-react'

export default function Stage4Positional({ activeModel }) {
  const [seqLen, setSeqLen] = useState(36)
  const [dModel, setDModel] = useState(48)
  const [sampleText, setSampleText] = useState('The dog saw another dog running in the park.')
  const [pos1, setPos1] = useState(1)
  const [pos2, setPos2] = useState(4)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    handleRun()
  }, [activeModel, seqLen, dModel])

  const handleRun = async () => {
    setLoading(true)
    try {
      const res = await fetchPositional({
        model_id: activeModel,
        seq_len: seqLen,
        d_model: dModel,
        sample_text: sampleText,
        pos1: pos1,
        pos2: pos2
      })
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const getSurfaceData = () => {
    if (!data?.sinusoidal_surface) return []
    return [{
      z: data.sinusoidal_surface.z,
      type: 'surface',
      colorscale: 'Viridis',
      colorbar: { title: 'Amplitude' },
      contours: {
        z: { show: true, usecolormap: true, project: { z: true } }
      }
    }]
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>〰️ Stage 4: Positional Encoding — Injecting Sequence Order</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Self-attention is <strong>permutation invariant</strong> (it cannot tell order apart). Positional encodings add position-dependent frequencies so the model knows where words sit.
        </p>
      </div>

      {/* Controls */}
      <div className="glass-card p-5 grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label className="text-xs font-semibold text-slate-300">Sequence Length: {seqLen}</label>
          <input
            type="range"
            min="12"
            max="64"
            value={seqLen}
            onChange={(e) => setSeqLen(parseInt(e.target.value))}
            className="w-full mt-2 accent-indigo-500 cursor-pointer"
          />
        </div>
        <div>
          <label className="text-xs font-semibold text-slate-300">Dimension (d_model): {dModel}</label>
          <input
            type="range"
            min="16"
            max="64"
            step="8"
            value={dModel}
            onChange={(e) => setDModel(parseInt(e.target.value))}
            className="w-full mt-2 accent-indigo-500 cursor-pointer"
          />
        </div>
      </div>

      {/* 3D Wave Surface */}
      <div className="glass-card p-5 space-y-3">
        <h3 className="text-sm font-bold text-slate-200">
          3D Sinusoidal Positional Encoding Wave Surface (Vaswani et al. 2017)
        </h3>
        <p className="text-xs text-slate-400">
          Low dimension indices oscillate with high frequencies; high dimension indices oscillate with long wavelengths.
        </p>
        <Plotly3D
          data={getSurfaceData()}
          layout={{
            scene: {
              xaxis: { title: 'Dimension (i)' },
              yaxis: { title: 'Position (pos)' },
              zaxis: { title: 'Amplitude (-1 to 1)', range: [-1.1, 1.1] }
            }
          }}
        />
      </div>

      {/* Vector Addition Lab */}
      {data?.vector_addition && (
        <div className="glass-card p-5 space-y-4">
          <h3 className="text-sm font-bold text-slate-200">
            Vector Addition Demo: E_final = E_token + E_pos
          </h3>
          <p className="text-xs text-slate-400">
            When the same token (e.g. <code>'dog'</code>) appears at two different positions, their raw token vectors are 100% identical. Adding positional encoding disambiguates their roles!
          </p>

          <div className="grid grid-cols-2 gap-4 text-center">
            <div className="p-4 bg-slate-900 rounded-xl border border-slate-800">
              <span className="text-xs text-slate-400">Raw Token Cosine Sim (E_token)</span>
              <div className="text-xl font-bold text-indigo-400 mt-1">
                {data.vector_addition.raw_cosine}
              </div>
              <span className="text-[10px] text-slate-500">Identical token at two positions</span>
            </div>
            <div className="p-4 bg-slate-900 rounded-xl border border-slate-800">
              <span className="text-xs text-slate-400">Combined Cosine Sim (E_token + E_pos)</span>
              <div className="text-xl font-bold text-emerald-400 mt-1">
                {data.vector_addition.combined_cosine}
              </div>
              <span className="text-[10px] text-emerald-500">Disambiguated by positional frequencies!</span>
            </div>
          </div>
        </div>
      )}

      {/* Viva Notes */}
      <VivaNotes title="Explain This: Positional Encoding Math (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Why Sine and Cosine?</strong> For any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear rotation of $PE_{pos}$ via angle addition formulas, allowing attention to attend by relative distance.
          </p>
          <p>
            • <strong>Absolute (GPT-2) vs Rotary (RoPE):</strong> GPT-2 uses learned absolute embeddings ($W_{PE}$). Modern models (LLaMA, Mistral) use RoPE (Rotary Position Embeddings), which rotate query and key vectors in complex 2D planes, supporting easy context extension.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
