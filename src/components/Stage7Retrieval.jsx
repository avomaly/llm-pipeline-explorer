import React, { useState, useEffect } from 'react'
import { runRetrieval } from '../api/client'
import Plotly3D from './Plotly3D'
import VivaNotes from './VivaNotes'
import { Search, Play, RefreshCw, FileText } from 'lucide-react'

export default function Stage7Retrieval({ defaultDocuments }) {
  const [docs, setDocs] = useState(defaultDocuments?.join('\n') || '')
  const [query, setQuery] = useState('How does a transformer know the position of words in a sentence?')
  const [topK, setTopK] = useState(3)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (defaultDocuments && !docs) {
      setDocs(defaultDocuments.join('\n'))
    }
  }, [defaultDocuments])

  useEffect(() => {
    handleSearch()
  }, [])

  const handleSearch = async () => {
    if (!query.trim()) return
    const docList = docs.split('\n').filter((d) => d.trim().length > 0)
    if (docList.length < 2) return

    setLoading(true)
    try {
      const res = await runRetrieval({
        documents: docList,
        query: query,
        top_k: topK
      })
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const getRetrieval3DData = () => {
    if (!data?.doc_points || !data?.query_coord) return []
    const traces = []

    // 1. Corpus chunks
    const normalDocs = data.doc_points.filter((d) => !d.is_retrieved)
    if (normalDocs.length > 0) {
      traces.push({
        x: normalDocs.map((d) => d.x),
        y: normalDocs.map((d) => d.y),
        z: normalDocs.map((d) => d.z),
        mode: 'markers',
        type: 'scatter3d',
        name: 'Corpus Docs',
        marker: { size: 6, color: '#64748b', opacity: 0.7 },
        hoverinfo: 'text',
        hovertext: normalDocs.map((d) => d.text.slice(0, 80) + '...')
      })
    }

    // 2. Top-K retrieved chunks
    const topDocs = data.doc_points.filter((d) => d.is_retrieved)
    if (topDocs.length > 0) {
      traces.push({
        x: topDocs.map((d) => d.x),
        y: topDocs.map((d) => d.y),
        z: topDocs.map((d) => d.z),
        mode: 'markers+text',
        type: 'scatter3d',
        name: 'Top-K Retrieved',
        text: topDocs.map((_, i) => `#${i + 1}`),
        textposition: 'top center',
        textfont: { size: 12, color: '#34d399' },
        marker: { size: 11, color: '#10b981', line: { color: '#ffffff', width: 2 } },
        hoverinfo: 'text',
        hovertext: topDocs.map((d) => `<b>Retrieved:</b><br>${d.text}`)
      })
    }

    // 3. Query Point
    const [qx, qy, qz] = data.query_coord
    traces.push({
      x: [qx],
      y: [qy],
      z: [qz],
      mode: 'markers+text',
      type: 'scatter3d',
      name: 'User Query',
      text: ['Query'],
      textposition: 'bottom center',
      textfont: { size: 14, color: '#f87171' },
      marker: { size: 13, color: '#ef4444', symbol: 'diamond', line: { color: '#ffffff', width: 2 } },
      hoverinfo: 'text',
      hovertext: `<b>Query:</b> ${query}`
    })

    // 4. Lines connecting query to top-k
    topDocs.forEach((d, idx) => {
      traces.push({
        x: [qx, d.x],
        y: [qy, d.y],
        z: [qz, d.z],
        mode: 'lines',
        type: 'scatter3d',
        name: `Match #${idx + 1}`,
        line: { color: '#10b981', width: 5, dash: 'dash' }
      })
    })

    return traces
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>🔍 Stage 7: Semantic Retrieval Demo — RAG Foundation in 3D</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Document chunks and user queries are embedded into the <strong>exact same vector space</strong> using Sentence-Transformers, enabling cosine distance retrieval.
        </p>
      </div>

      {/* Query Search */}
      <div className="glass-card p-5 space-y-4">
        <div>
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">Search Query</label>
          <div className="flex gap-3 mt-1.5">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="flex-1 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white font-mono"
            />
            <button
              onClick={handleSearch}
              disabled={loading}
              className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-semibold text-white flex items-center gap-2 shadow-md shadow-indigo-600/30"
            >
              {loading ? <RefreshCw size={14} className="animate-spin" /> : <Search size={14} />}
              <span>Retrieve</span>
            </button>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <span className="text-xs text-slate-400">Top-K Results: {topK}</span>
          <input
            type="range"
            min="1"
            max="5"
            value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value))}
            className="w-48 accent-indigo-500 cursor-pointer"
          />
        </div>
      </div>

      {/* 3D RAG Space */}
      <div className="glass-card p-5 space-y-3">
        <h3 className="text-sm font-bold text-slate-200">
          3D Vector Retrieval Space: Query vs Document Cloud
        </h3>
        <p className="text-xs text-slate-400">
          Emerald nodes indicate Top-K retrieved chunks linked to the query via vector distance.
        </p>
        <Plotly3D data={getRetrieval3DData()} />
      </div>

      {/* Retrieved Chunks List */}
      {data?.results && (
        <div className="glass-card p-5 space-y-3">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Top Retrieved Chunks (Ranked by Cosine Similarity):
          </h4>
          <div className="space-y-2.5">
            {data.results.map((r, i) => (
              <div
                key={i}
                className="p-3 rounded-xl bg-slate-900/90 border border-emerald-500/30 border-l-4 border-l-emerald-500 flex items-start justify-between gap-4"
              >
                <div>
                  <div className="flex items-center gap-2 mb-1">
                    <span className="text-xs font-bold text-emerald-400">Rank #{i + 1}</span>
                    <span className="text-[10px] text-slate-500">• Chunk #{r.index}</span>
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed">{r.text}</p>
                </div>
                <div className="text-right shrink-0">
                  <span className="text-xs font-mono font-bold text-emerald-400">
                    {r.score.toFixed(4)}
                  </span>
                  <div className="text-[10px] text-slate-500">Cosine Sim</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Viva Notes */}
      <VivaNotes title="Explain This: RAG Architecture & Bi-Encoders (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Bi-Encoder vs Cross-Encoder:</strong> Bi-encoders embed queries and documents independently ($O(1)$ search after indexing). Cross-encoders process `Query + Doc` together through all self-attention layers ($O(N)$ passes per query). Best practice: Bi-encoder for fast retrieval, Cross-encoder for re-ranking.
          </p>
          <p>
            • <strong>Swapping in FAISS:</strong> Our modular `VectorStore` uses pure NumPy cosine similarity. To swap in `faiss-cpu`: create an <code>IndexFlatIP(D)</code> (Inner Product on normalized vectors), add embeddings, and call <code>index.search(q, k)</code>.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
