import React, { useState, useEffect } from 'react'
import { fetchPipelineTrace } from '../api/client'
import VivaNotes from './VivaNotes'
import { ArrowRight, Play, RefreshCw, CheckCircle2 } from 'lucide-react'

export default function Stage8Summary({ activeModel, activePrompt }) {
  const [sentence, setSentence] = useState(activePrompt || 'Artificial intelligence models understand text through vectors')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    handleTrace()
  }, [activeModel])

  useEffect(() => {
    if (activePrompt) {
      setSentence(activePrompt)
    }
  }, [activePrompt])

  const handleTrace = async () => {
    if (!sentence.trim()) return
    setLoading(true)
    try {
      const res = await fetchPipelineTrace(sentence, activeModel)
      setData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>📊 Stage 8: Pipeline Summary & Viva Examination Master Guide</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Trace a single sentence through all LLM stages end-to-end, with a comprehensive viva cheat sheet.
        </p>
      </div>

      {/* Input */}
      <div className="glass-card p-5 space-y-3">
        <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Sentence to Trace End-to-End
        </label>
        <div className="flex gap-3">
          <input
            type="text"
            value={sentence}
            onChange={(e) => setSentence(e.target.value)}
            className="flex-1 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white font-mono"
          />
          <button
            onClick={handleTrace}
            disabled={loading}
            className="px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-semibold text-white flex items-center gap-2 shadow-md shadow-indigo-600/30"
          >
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            <span>Run Pipeline Trace</span>
          </button>
        </div>
      </div>

      {/* Pipeline Flowchart / Trace Steps */}
      {data && (
        <div className="space-y-4">
          {/* Step 1: Raw text */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-between">
            <div>
              <span className="text-[10px] font-bold uppercase text-indigo-400">Step 1: Raw String</span>
              <p className="text-sm font-mono text-slate-200 mt-0.5">"{sentence}"</p>
            </div>
            <div className="text-xs font-mono text-slate-400">{data.char_count} chars</div>
          </div>

          {/* Step 2: Tokenization */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-[10px] font-bold uppercase text-indigo-400">Step 2: Subword Tokenizer (BPE)</span>
              <span className="text-xs font-mono text-indigo-300">{data.token_count} tokens</span>
            </div>
            <div className="flex flex-wrap gap-2">
              {data.tokens.map((t, i) => (
                <span key={i} className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200">
                  {t} <span className="text-slate-500 text-[10px]">({data.token_ids[i]})</span>
                </span>
              ))}
            </div>
          </div>

          {/* Step 3 & 4: Embeddings + Positional */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
            <span className="text-[10px] font-bold uppercase text-indigo-400">Step 3 & 4: Embedding Lookup & Positional Sum</span>
            <p className="text-xs text-slate-300">
              Looked up in <code>W_E</code> and <code>W_PE</code> ➔ Combined input tensor: <code>[{data.token_count}, {data.vector_dim}]</code>
            </p>
            <div className="p-2.5 bg-slate-950 rounded font-mono text-[11px] text-slate-400">
              Token '{data.tokens[0]}' first 6 dims: [{data.first_token_preview.join(', ')}...]
            </div>
          </div>

          {/* Step 5: Multi-Head Attention */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-1">
            <span className="text-[10px] font-bold uppercase text-indigo-400">Step 5: Multi-Head Self-Attention Blocks</span>
            <p className="text-xs text-slate-300">
              Processed through <strong>{data.num_layers} Transformer Blocks</strong> with {data.num_heads} attention heads each, applying causal autoregressive masking.
            </p>
          </div>

          {/* Step 6: Next-token predictions */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
            <span className="text-[10px] font-bold uppercase text-emerald-400">Step 6: Unembedding Head & Next-Token Sampling</span>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-2 font-mono text-xs">
              {data.top_predictions.map((p, i) => (
                <div key={i} className="p-2 rounded bg-slate-950 border border-slate-800 text-center">
                  <div className="font-bold text-emerald-400">'{p.token}'</div>
                  <div className="text-[10px] text-slate-400 mt-1">{p.percentage}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Master Viva Cheat Sheet */}
      <VivaNotes title="🎓 Master Viva Examination Cheat Sheet (BTech AIML Exam Guide)">
        <div className="space-y-4 text-xs">
          <div>
            <h5 className="font-bold text-indigo-300 mb-1">1. Tokenization Traps</h5>
            <p>
              • <strong>Why not word-level?</strong> Infinite vocabulary, massive embedding matrix, fails on out-of-vocabulary (OOV) words.<br/>
              • <strong>Why GPT-2 has 0 OOV:</strong> Byte-Level BPE starts from 256 raw UTF-8 bytes; any text is representable without <code>&lt;UNK&gt;</code>.<br/>
              • <strong>The `Ġ` symbol:</strong> Marker for leading space attached to the next word.
            </p>
          </div>
          <div>
            <h5 className="font-bold text-indigo-300 mb-1">2. Embeddings & Geometry</h5>
            <p>
              • <strong>Context-free vs Contextual:</strong> Initial embedding matrix $W_E$ is context-free. Attention adds contextual information.<br/>
              • <strong>Why analogies work:</strong> High-dimensional embeddings naturally represent relational concepts as parallel directional offset vectors.
            </p>
          </div>
          <div>
            <h5 className="font-bold text-indigo-300 mb-1">3. Positional Encoding & Attention</h5>
            <p>
              • <strong>Why divide by √d_k in attention?</strong> Dot product variance scales with d_k; dividing prevents softmax saturation and vanishing gradients.<br/>
              • <strong>Causal mask:</strong> Lower-triangular mask (M_ij = -infinity for future tokens) prevents autoregressive decoders from attending to future tokens.
            </p>
          </div>
          <div>
            <h5 className="font-bold text-indigo-300 mb-1">4. Sampling & RAG</h5>
            <p>
              • <strong>Temperature on logits:</strong> Scales exponents in softmax ($z/T$), controlling entropy while maintaining valid probability distribution.<br/>
              • <strong>Top-P (Nucleus):</strong> Dynamically adapts candidate pool size based on cumulative probability mass.
            </p>
          </div>
        </div>
      </VivaNotes>
    </div>
  )
}
