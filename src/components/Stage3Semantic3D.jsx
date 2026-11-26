import React, { useState, useEffect } from 'react'
import { fetchSemantic3D } from '../api/client'
import Plotly3D from './Plotly3D'
import VivaNotes from './VivaNotes'
import { Globe, RefreshCw, Play, ArrowRight } from 'lucide-react'

export default function Stage3Semantic3D({ activeModel, presetClusters }) {
  const [selectedCats, setSelectedCats] = useState(['Animals', 'Countries & Cities', 'Computer Tech', 'Royalty'])
  const [customWords, setCustomWords] = useState('robot, neural, galaxy, pizza')
  const [method, setMethod] = useState('PCA')
  const [perplexity, setPerplexity] = useState(7)
  const [nNeighbors, setNNeighbors] = useState(5)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [activeTab, setActiveTab] = useState('cluster') // 'cluster' | 'analogy'

  // Analogy words
  const [anA, setAnA] = useState('king')
  const [anB, setAnB] = useState('man')
  const [anC, setAnC] = useState('woman')

  useEffect(() => {
    handleRun()
  }, [activeModel, method, selectedCats])

  const handleRun = async () => {
    setLoading(true)
    try {
      const res = await fetchSemantic3D({
        model_id: activeModel,
        categories: selectedCats,
        custom_words: customWords,
        method: method,
        perplexity: perplexity,
        n_neighbors: nNeighbors,
        analogy_a: anA,
        analogy_b: anB,
        analogy_c: anC
      })
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  // Build Plotly Data for Clusters
  const getClusterPlotData = () => {
    if (!data?.points) return []
    const categories = [...new Set(data.points.map((p) => p.category))]
    const palette = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899', '#14b8a6']

    return categories.map((cat, idx) => {
      const pts = data.points.filter((p) => p.category === cat)
      return {
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        z: pts.map((p) => p.z),
        text: pts.map((p) => p.word),
        mode: 'markers+text',
        name: cat,
        type: 'scatter3d',
        textposition: 'top center',
        textfont: { size: 11, color: '#f8fafc' },
        marker: {
          size: 7,
          color: palette[idx % palette.length],
          opacity: 0.9,
          line: { color: '#ffffff', width: 1.5 }
        },
        hoverinfo: 'text',
        hovertext: pts.map((p) => `<b>${p.word}</b><br>Cat: ${cat}<br>X: ${p.x}, Y: ${p.y}, Z: ${p.z}`)
      }
    })
  }

  // Build Plotly Data for Analogy
  const getAnalogyPlotData = () => {
    if (!data?.analogy) return []
    const pts = data.analogy.points
    const words = Object.keys(pts)
    const traces = []

    // Points
    traces.push({
      x: words.map((w) => pts[w][0]),
      y: words.map((w) => pts[w][1]),
      z: words.map((w) => pts[w][2]),
      text: words,
      mode: 'markers+text',
      type: 'scatter3d',
      name: 'Concepts',
      textposition: 'top center',
      textfont: { size: 13, color: '#ffffff' },
      marker: { size: 9, color: '#6366f1', line: { color: '#ffffff', width: 2 } }
    })

    // Vector Lines
    const colors = ['#ef4444', '#10b981']
    data.analogy.pairs.forEach((pair, idx) => {
      const [w1, w2] = pair
      if (pts[w1] && pts[w2]) {
        traces.push({
          x: [pts[w1][0], pts[w2][0]],
          y: [pts[w1][1], pts[w2][1]],
          z: [pts[w1][2], pts[w2][2]],
          mode: 'lines',
          type: 'scatter3d',
          name: `${w1} ➔ ${w2}`,
          line: { color: colors[idx % colors.length], width: 6 }
        })
      }
    })

    return traces
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>🌐 Stage 3: 3D Semantic Space — Vector Geometry & Analogies</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Dimensionality reduction (PCA, t-SNE, UMAP) reveals geometric semantic clusters and parallel vector arithmetic in 3D.
        </p>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-slate-800 gap-4">
        <button
          onClick={() => setActiveTab('cluster')}
          className={`pb-2.5 text-xs font-semibold border-b-2 transition-colors ${
            activeTab === 'cluster' ? 'border-indigo-500 text-indigo-400' : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          📍 3D Cluster Visualizer
        </button>
        <button
          onClick={() => setActiveTab('analogy')}
          className={`pb-2.5 text-xs font-semibold border-b-2 transition-colors ${
            activeTab === 'analogy' ? 'border-indigo-500 text-indigo-400' : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          🏹 3D Word Analogy (king - man + woman ≈ queen)
        </button>
      </div>

      {activeTab === 'cluster' && (
        <div className="space-y-5">
          {/* Controls */}
          <div className="glass-card p-4 grid grid-cols-1 md:grid-cols-4 gap-4">
            <div>
              <label className="text-[11px] font-semibold text-slate-400 uppercase">Algorithm</label>
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value)}
                className="w-full mt-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-white"
              >
                <option value="PCA">PCA (Fast Global Variance)</option>
                <option value="t-SNE">t-SNE (Local Clusters)</option>
                <option value="UMAP">UMAP (Balanced)</option>
              </select>
            </div>

            <div>
              <label className="text-[11px] font-semibold text-slate-400 uppercase">Custom Words</label>
              <input
                type="text"
                value={customWords}
                onChange={(e) => setCustomWords(e.target.value)}
                className="w-full mt-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-white"
                placeholder="comma-separated"
              />
            </div>

            <div className="md:col-span-2 flex items-end justify-end">
              <button
                onClick={handleRun}
                disabled={loading}
                className="flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white shadow-md shadow-indigo-600/30"
              >
                {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
                <span>Update 3D Plot</span>
              </button>
            </div>
          </div>

          {/* 3D Visualizer */}
          <div className="glass-card p-4">
            <h3 className="text-sm font-bold text-slate-200 mb-2">
              Rotatable 3D Word Embedding Space ({method})
            </h3>
            <Plotly3D data={getClusterPlotData()} />
            <p className="text-[11px] text-slate-500 mt-2">
              💡 Click and drag to rotate the 3D space in any direction. Scroll to zoom in/out. Hover over nodes to view exact 3D coordinates.
            </p>
          </div>
        </div>
      )}

      {activeTab === 'analogy' && (
        <div className="space-y-5">
          <div className="glass-card p-5 space-y-4">
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="text-xs text-slate-400 font-semibold">Word A (+)</label>
                <input
                  type="text"
                  value={anA}
                  onChange={(e) => setAnA(e.target.value)}
                  className="w-full mt-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-white font-mono"
                />
              </div>
              <div>
                <label className="text-xs text-slate-400 font-semibold">Word B (-)</label>
                <input
                  type="text"
                  value={anB}
                  onChange={(e) => setAnB(e.target.value)}
                  className="w-full mt-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-white font-mono"
                />
              </div>
              <div>
                <label className="text-xs text-slate-400 font-semibold">Word C (+)</label>
                <input
                  type="text"
                  value={anC}
                  onChange={(e) => setAnC(e.target.value)}
                  className="w-full mt-1 bg-slate-900 border border-slate-700 rounded-lg p-2 text-xs text-white font-mono"
                />
              </div>
            </div>

            <div className="flex justify-end">
              <button
                onClick={handleRun}
                className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold rounded-lg text-white"
              >
                Compute Analogy Vector
              </button>
            </div>
          </div>

          {data?.analogy && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="glass-card p-4 space-y-3">
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                  Predicted Nearest Neighbors:
                </h4>
                <div className="space-y-1.5 font-mono text-xs">
                  {data.analogy.ranking.slice(0, 5).map((r, i) => (
                    <div key={r.word} className="p-2 rounded bg-slate-900 flex justify-between items-center">
                      <span className="font-bold text-emerald-400">#{i + 1} {r.word}</span>
                      <span className="text-slate-400">cos: {r.score}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="md:col-span-2 glass-card p-4">
                <h4 className="text-xs font-bold text-slate-200 mb-2">
                  Parallel 3D Vector Translation Arrows
                </h4>
                <Plotly3D data={getAnalogyPlotData()} style={{ height: '420px' }} />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Viva Notes */}
      <VivaNotes title="Explain This: Semantic Manifolds & Analogy Geometry (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Why linear analogies work:</strong> Language models organize word vectors so that relational concepts (e.g. gender or tense) point in roughly the same direction across pairs. Adding and subtracting vectors shifts coordinates along that semantic translation axis.
          </p>
          <p>
            • <strong>PCA vs t-SNE vs UMAP:</strong> PCA is linear and preserves global variance. t-SNE captures fine local neighborhoods but scrambles global distances. UMAP preserves both local and global topology much faster.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
