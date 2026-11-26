import React from 'react'
import { X, Cpu, Layers, Grid, Database, Hash, Sparkles } from 'lucide-react'

export default function ModelInfoModal({ isOpen, onClose, modelInfo, loading }) {
  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm animate-fadeIn">
      <div className="theme-card w-full max-w-lg p-6 relative shadow-2xl border-cyan-500/30">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
        >
          <X size={18} />
        </button>

        <div className="flex items-center gap-3 mb-5">
          <div className="w-10 h-10 rounded-xl bg-cyan-500/20 text-cyan-400 flex items-center justify-center">
            <Cpu size={22} />
          </div>
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <span>{modelInfo?.model_id || 'distilgpt2'}</span>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-mono">
                {modelInfo?.device || 'CPU'}
              </span>
            </h3>
            <p className="text-xs text-slate-400">Real loaded PyTorch architecture & parameter metrics</p>
          </div>
        </div>

        {loading ? (
          <div className="space-y-3">
            <div className="h-14 skeleton-pulse" />
            <div className="h-14 skeleton-pulse" />
            <div className="h-14 skeleton-pulse" />
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-slate-400 text-[11px] flex items-center gap-1.5">
                  <Hash size={13} className="text-cyan-400" /> Total Parameters
                </span>
                <div className="text-lg font-bold text-cyan-400 mt-1">
                  {modelInfo?.parameter_count_formatted || '81.9M'}
                </div>
                <span className="text-[10px] text-slate-500">
                  {modelInfo?.parameter_count?.toLocaleString()} weights
                </span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-slate-400 text-[11px] flex items-center gap-1.5">
                  <Database size={13} className="text-emerald-400" /> Vocabulary Size
                </span>
                <div className="text-lg font-bold text-emerald-400 mt-1">
                  {modelInfo?.vocab_size?.toLocaleString() || '50,257'}
                </div>
                <span className="text-[10px] text-slate-500">Byte-Level BPE tokens</span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-slate-400 text-[11px] flex items-center gap-1.5">
                  <Grid size={13} className="text-purple-400" /> Embedding Dim (D)
                </span>
                <div className="text-lg font-bold text-purple-400 mt-1">
                  {modelInfo?.embedding_dim || 768}
                </div>
                <span className="text-[10px] text-slate-500">Hidden vector width</span>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/80 border border-slate-800">
                <span className="text-slate-400 text-[11px] flex items-center gap-1.5">
                  <Layers size={13} className="text-amber-400" /> Layers × Heads
                </span>
                <div className="text-lg font-bold text-amber-400 mt-1">
                  {modelInfo?.num_layers || 6}L × {modelInfo?.num_heads || 12}H
                </div>
                <span className="text-[10px] text-slate-500">
                  Head dim: {modelInfo?.head_dim || 64}
                </span>
              </div>
            </div>

            <div className="p-3 rounded-xl bg-slate-900/50 border border-slate-800 text-[11px] text-slate-400 space-y-1">
              <div className="flex justify-between">
                <span>Architecture:</span>
                <span className="font-mono text-slate-200">{modelInfo?.architecture || 'GPT2LMHeadModel'}</span>
              </div>
              <div className="flex justify-between">
                <span>Max Context Window:</span>
                <span className="font-mono text-slate-200">{modelInfo?.max_positions || 1024} tokens</span>
              </div>
              <div className="flex justify-between">
                <span>Execution Mode:</span>
                <span className="font-mono text-emerald-400">Zero-API / Local CPU</span>
              </div>
            </div>
          </div>
        )}

        <div className="mt-5 flex justify-end">
          <button
            onClick={onClose}
            className="btn-secondary text-xs"
          >
            Close Panel
          </button>
        </div>
      </div>
    </div>
  )
}
