import React, { useState, useEffect } from 'react'
import { fetchEmbeddings } from '../api/client'
import VivaNotes from './VivaNotes'
import { Layers, Play, RefreshCw, BarChart3 } from 'lucide-react'

export default function Stage2Embeddings({ activeModel, sampleTexts, activePrompt }) {
  const [inputText, setInputText] = useState(activePrompt || sampleTexts?.['Standard Sentence'] || 'The quick brown fox jumps over the lazy dog.')
  const [sentA, setSentA] = useState('The puppy ran across the green park.')
  const [sentB, setSentB] = useState('A young dog was sprinting on the grass.')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    handleRun()
  }, [activeModel])

  useEffect(() => {
    if (activePrompt) {
      setInputText(activePrompt)
    }
  }, [activePrompt])

  const handleRun = async () => {
    if (!inputText.trim()) return
    setLoading(true)
    try {
      const res = await fetchEmbeddings(inputText, activeModel, sentB)
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const handleCompare = async () => {
    try {
      const res = await fetchEmbeddings(sentA, activeModel, sentB)
      if (data) {
        setData({
          ...data,
          sentence_embedding: {
            ...data.sentence_embedding,
            compare_score: res.sentence_embedding.compare_score
          }
        })
      }
    } catch (err) {
      console.error(err)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>📐 Stage 2: Embeddings — Converting Discrete Tokens to Dense Vectors</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          An embedding layer maps each integer Token ID into a continuous high-dimensional vector via a learned weight matrix lookup: <code>x_t = W_E[token_id] ∈ ℝ^D</code>.
        </p>
      </div>

      {/* Input */}
      <div className="glass-card p-5 space-y-3">
        <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Input Text to Embed
        </label>
        <textarea
          rows={2}
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          className="w-full bg-slate-900 border border-slate-700 rounded-xl p-3 text-sm text-slate-100 font-mono focus:outline-none focus:border-indigo-500"
        />
        <div className="flex justify-end">
          <button
            onClick={handleRun}
            disabled={loading}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white transition-all shadow-md shadow-indigo-600/30"
          >
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            <span>Extract Embeddings</span>
          </button>
        </div>
      </div>

      {data && (
        <div className="space-y-6">
          {/* Matrix Stats */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="glass-card p-4">
              <span className="text-xs text-slate-400">Vocabulary Size (|V|)</span>
              <div className="text-xl font-bold text-slate-100 mt-1">{data.vocab_size.toLocaleString()}</div>
            </div>
            <div className="glass-card p-4">
              <span className="text-xs text-slate-400">Embedding Dimension (D)</span>
              <div className="text-xl font-bold text-indigo-400 mt-1">{data.hidden_dim}</div>
            </div>
            <div className="glass-card p-4">
              <span className="text-xs text-slate-400">Sequence Tokens</span>
              <div className="text-xl font-bold text-emerald-400 mt-1">{data.token_inspector.length}</div>
            </div>
            <div className="glass-card p-4">
              <span className="text-xs text-slate-400">Matrix Parameters</span>
              <div className="text-xl font-bold text-purple-400 mt-1">
                {((data.vocab_size * data.hidden_dim) / 1e6).toFixed(1)} M
              </div>
            </div>
          </div>

          {/* Token Dimension Inspector */}
          <div className="glass-card p-5 space-y-3">
            <h3 className="text-sm font-bold text-slate-200">
              Token Embedding Matrix Lookup (First 10 Dimensions & L2 Norms)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="p-2">Pos</th>
                    <th className="p-2">Token</th>
                    <th className="p-2">Token ID</th>
                    <th className="p-2">||v|| (Norm)</th>
                    {Array.from({ length: 6 }).map((_, i) => (
                      <th key={i} className="p-2">d_{i}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {data.token_inspector.map((t) => (
                    <tr key={t.position} className="hover:bg-slate-800/40">
                      <td className="p-2 text-slate-500">#{t.position}</td>
                      <td className="p-2 font-bold text-indigo-300">{t.token}</td>
                      <td className="p-2 text-slate-300">{t.token_id}</td>
                      <td className="p-2 text-emerald-400">{t.norm}</td>
                      {t.first_10_dims.slice(0, 6).map((val, idx) => (
                        <td key={idx} className="p-2 text-slate-400">{val}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Sentence Embeddings Lab */}
          <div className="glass-card p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-bold text-slate-200">
                  Sentence Embeddings (sentence-transformers/all-MiniLM-L6-v2)
                </h3>
                <p className="text-xs text-slate-400">
                  Unlike token embeddings, sentence embeddings pool representations across all tokens to capture full contextual meaning (D = {data.sentence_embedding.dim}).
                </p>
              </div>
              <div className="text-right text-xs text-slate-400">
                <span>Norm: <strong className="text-slate-200">{data.sentence_embedding.norm}</strong></span> |
                <span> Mean: <strong className="text-slate-200">{data.sentence_embedding.mean}</strong></span>
              </div>
            </div>

            {/* Compare Lab */}
            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3">
              <span className="text-xs font-semibold text-indigo-300">Live Cosine Similarity Comparison:</span>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <input
                  type="text"
                  value={sentA}
                  onChange={(e) => setSentA(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg p-2.5 text-xs text-slate-200"
                />
                <input
                  type="text"
                  value={sentB}
                  onChange={(e) => setSentB(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg p-2.5 text-xs text-slate-200"
                />
              </div>

              <div className="flex items-center justify-between">
                <button
                  onClick={handleCompare}
                  className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white"
                >
                  Calculate Cosine Similarity
                </button>
                {data.sentence_embedding.compare_score !== null && (
                  <div className="text-sm font-bold text-emerald-400">
                    Cosine Similarity: {data.sentence_embedding.compare_score}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Viva Notes */}
      <VivaNotes title="Explain This: Token vs Sentence Embeddings (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Token Embeddings (W_E):</strong> Are <strong>context-free</strong> lookup tables. The token `'apple'` gets the exact same initial vector whether in *"apple pie"* or *"apple stock"*.
          </p>
          <p>
            • <strong>Contextual Embeddings:</strong> After passing through Transformer self-attention blocks, the representation of each token dynamically absorbs information from surrounding tokens.
          </p>
          <p>
            • <strong>Why 768 dimensions?</strong> Power-of-2 dimensions match GPU tensor core memory alignment, maximizing SIMD throughput.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
