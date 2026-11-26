import React, { useState, useEffect } from 'react'
import {
  X,
  Play,
  Pause,
  ChevronRight,
  ChevronLeft,
  Sparkles,
  Puzzle,
  Layers,
  Activity,
  Eye,
  Dice5,
  RefreshCw
} from 'lucide-react'
import { fetchPipelineTrace } from '../api/client'

const TRACE_STEPS = [
  { id: 1, title: 'Tokenizer', icon: Puzzle, desc: 'Splitting text into discrete subword IDs' },
  { id: 2, title: 'Token Embeddings', icon: Layers, desc: 'Looking up 768-D dense vectors in W_E' },
  { id: 3, title: 'Positional Encoding', icon: Activity, desc: 'Adding order vectors to break permutation symmetry' },
  { id: 4, title: 'Multi-Head Attention', icon: Eye, desc: 'Contextual mixing across 6 layers & 12 heads' },
  { id: 5, title: 'Next-Token Sampling', icon: Dice5, desc: 'Softmax logits & top candidate probabilities' }
]

export default function PipelineTracerModal({
  isOpen,
  onClose,
  sentence,
  activeModel
}) {
  const [currentStep, setCurrentStep] = useState(1)
  const [isPlaying, setIsPlaying] = useState(false)
  const [traceData, setTraceData] = useState(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (isOpen) {
      setCurrentStep(1)
      setIsPlaying(false)
      loadTrace()
    }
  }, [isOpen, sentence, activeModel])

  const loadTrace = async () => {
    setLoading(true)
    try {
      const res = await fetchPipelineTrace(sentence, activeModel)
      setTraceData(res)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  // Auto-play timer
  useEffect(() => {
    let timer
    if (isPlaying && isOpen) {
      timer = setInterval(() => {
        setCurrentStep((prev) => {
          if (prev >= 5) {
            setIsPlaying(false)
            return 5
          }
          return prev + 1
        })
      }, 2500)
    }
    return () => clearInterval(timer)
  }, [isPlaying, isOpen])

  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-md animate-fadeIn">
      <div className="theme-card w-full max-w-2xl p-6 relative border-cyan-500/40 shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Top Header */}
        <div className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-cyan-500/20 text-cyan-400">
              <Sparkles size={20} className="animate-spin" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <span>LLM Pipeline Tracer</span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300">
                  Step {currentStep} of 5
                </span>
              </h3>
              <p className="text-xs text-slate-400">Live animated execution walkthrough</p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
          >
            <X size={18} />
          </button>
        </div>

        {/* Prompt Banner */}
        <div className="my-4 p-3 rounded-xl bg-slate-900/90 border border-slate-800 font-mono text-xs text-slate-300 flex items-center justify-between">
          <span className="truncate pr-4">"{sentence}"</span>
          <span className="text-[10px] text-cyan-400 shrink-0 font-sans">Active Sentence</span>
        </div>

        {/* Milestone Indicator Bar */}
        <div className="flex items-center justify-between gap-2 mb-6">
          {TRACE_STEPS.map((s) => {
            const Icon = s.icon
            const isCompleted = s.id < currentStep
            const isCurrent = s.id === currentStep

            return (
              <button
                key={s.id}
                onClick={() => setCurrentStep(s.id)}
                className={`flex-1 flex flex-col items-center gap-1.5 p-2 rounded-xl text-center transition-all ${
                  isCurrent
                    ? 'bg-cyan-500/20 border border-cyan-500 text-cyan-300 shadow-md shadow-cyan-500/10'
                    : isCompleted
                    ? 'bg-slate-900 border border-slate-700 text-emerald-400'
                    : 'bg-slate-900/40 border border-slate-800 text-slate-500'
                }`}
              >
                <div className={`p-1.5 rounded-lg ${isCurrent ? 'bg-cyan-500 text-slate-950 font-bold' : ''}`}>
                  <Icon size={14} />
                </div>
                <span className="text-[10px] font-semibold hidden sm:inline truncate max-w-[80px]">
                  {s.title}
                </span>
              </button>
            )
          })}
        </div>

        {/* Step Body Content */}
        <div className="flex-1 overflow-y-auto space-y-4 min-h-[220px]">
          {loading ? (
            <div className="h-44 flex items-center justify-center text-slate-400 gap-2">
              <RefreshCw size={18} className="animate-spin text-cyan-400" />
              <span className="text-xs">Computing PyTorch forward trace...</span>
            </div>
          ) : traceData ? (
            <div className="animate-fadeIn">
              {/* STEP 1 */}
              {currentStep === 1 && (
                <div className="space-y-3">
                  <div className="text-xs text-slate-300 font-semibold flex items-center justify-between">
                    <span>1. Byte-Pair Encoding (BPE) Split</span>
                    <span className="text-cyan-400 font-mono">{traceData.token_count} Tokens</span>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex flex-wrap gap-2">
                    {traceData.tokens.map((t, idx) => (
                      <span
                        key={idx}
                        className="px-2.5 py-1 rounded-lg bg-cyan-500/15 border border-cyan-500/40 text-xs font-mono font-bold text-cyan-300 shadow-sm"
                      >
                        {t} <span className="text-[10px] opacity-75 font-normal">#{traceData.token_ids[idx]}</span>
                      </span>
                    ))}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    The tokenizer matches substrings against DistilGPT2's 50,257 vocabulary rows, assigning an integer ID to each subword.
                  </p>
                </div>
              )}

              {/* STEP 2 */}
              {currentStep === 2 && (
                <div className="space-y-3">
                  <div className="text-xs text-slate-300 font-semibold flex items-center justify-between">
                    <span>2. Embedding Matrix (W_E) Lookup</span>
                    <span className="text-purple-400 font-mono">Shape: [{traceData.token_count}, {traceData.vector_dim}]</span>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-2">
                    <span className="text-xs font-mono text-purple-300">
                      Token '{traceData.tokens[0]}' (first 6 dims):
                    </span>
                    <div className="font-mono text-xs text-slate-300 bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                      [{traceData.first_token_preview.join(', ')}...]
                    </div>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Each integer token ID indexes a row in the <code>W_E</code> matrix (50,257 × 768), transforming discrete tokens into 768-dimensional continuous vector space.
                  </p>
                </div>
              )}

              {/* STEP 3 */}
              {currentStep === 3 && (
                <div className="space-y-3">
                  <div className="text-xs text-slate-300 font-semibold flex items-center justify-between">
                    <span>3. Positional Encoding Addition</span>
                    <span className="text-amber-400 font-mono">X_0 = E_tok + E_pos</span>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 font-mono text-xs text-slate-300 space-y-2">
                    <div className="flex justify-between items-center text-amber-300">
                      <span>Positions: [0 ... {traceData.token_count - 1}]</span>
                      <span>Positional Dim: {traceData.vector_dim}</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-[11px] text-slate-400">
                      Positional vectors disambiguate identical tokens so word order is preserved before attention.
                    </div>
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Because self-attention is permutation invariant, positional encodings inject position-specific frequencies directly into the vector representation.
                  </p>
                </div>
              )}

              {/* STEP 4 */}
              {currentStep === 4 && (
                <div className="space-y-3">
                  <div className="text-xs text-slate-300 font-semibold flex items-center justify-between">
                    <span>4. Multi-Head Self-Attention Blocks</span>
                    <span className="text-cyan-400 font-mono">{traceData.num_layers} Layers × {traceData.num_heads} Heads</span>
                  </div>
                  <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 font-mono text-xs text-slate-300 space-y-2">
                    <div className="text-cyan-300 font-bold">
                      softmax( Q K^T / √d_k ) V
                    </div>
                    <p className="text-[11px] text-slate-400 leading-relaxed">
                      Every token computes Query, Key, and Value projections. Tokens look back at earlier tokens through lower-triangular causal attention masking.
                    </p>
                  </div>
                </div>
              )}

              {/* STEP 5 */}
              {currentStep === 5 && (
                <div className="space-y-3">
                  <div className="text-xs text-slate-300 font-semibold flex items-center justify-between">
                    <span>5. Unembedding & Next-Token Sampling</span>
                    <span className="text-emerald-400 font-mono">Top Candidate Predictions</span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                    {traceData.top_predictions.map((p, idx) => (
                      <div
                        key={idx}
                        className={`p-2.5 rounded-xl border text-center font-mono ${
                          idx === 0
                            ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300 shadow-md shadow-emerald-500/10'
                            : 'bg-slate-900 border-slate-800 text-slate-300'
                        }`}
                      >
                        <div className="text-xs font-bold truncate">'{p.token}'</div>
                        <div className="text-[10px] text-slate-400 mt-1">{p.percentage}</div>
                      </div>
                    ))}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    The final hidden state vector is multiplied by the unembedding head to output vocabulary logits, transformed into probability distribution via Softmax.
                  </p>
                </div>
              )}
            </div>
          ) : null}
        </div>

        {/* Bottom Control Bar */}
        <div className="mt-6 pt-4 border-t border-slate-800 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              className="btn-secondary text-xs px-3 py-1.5"
            >
              {isPlaying ? <Pause size={13} className="text-amber-400" /> : <Play size={13} className="text-cyan-400" />}
              <span>{isPlaying ? 'Pause' : 'Auto-Play'}</span>
            </button>
            <span className="text-[10px] text-slate-500 hidden sm:inline">2.5s per step</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setCurrentStep((prev) => Math.max(1, prev - 1))}
              disabled={currentStep === 1}
              className="btn-secondary text-xs px-3 py-1.5"
            >
              <ChevronLeft size={14} />
              <span>Back</span>
            </button>

            <button
              onClick={() => {
                if (currentStep < 5) {
                  setCurrentStep((prev) => prev + 1)
                } else {
                  onClose()
                }
              }}
              className="btn-primary text-xs px-3.5 py-1.5"
            >
              <span>{currentStep === 5 ? 'Done' : 'Next Step'}</span>
              <ChevronRight size={14} />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
