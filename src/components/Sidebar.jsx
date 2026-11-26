import React from 'react'
import {
  Puzzle,
  Layers,
  Globe,
  Activity,
  Eye,
  Dice5,
  Search,
  CheckCircle2,
  GraduationCap,
  Check,
  Cpu,
  Trophy,
  ChevronRight
} from 'lucide-react'

export const PIPELINE_STAGES = [
  { id: 1, name: 'Tokenizer & BPE', icon: Puzzle, desc: 'Subword segmentation & byte BPE' },
  { id: 2, name: 'Embeddings Space', icon: Layers, desc: 'Matrix lookup & 768-D vectors' },
  { id: 3, name: '3D Semantic Geometry', icon: Globe, desc: 'PCA/t-SNE/UMAP & analogy arrows' },
  { id: 4, name: 'Positional Encoding', icon: Activity, desc: '3D sinusoidal waves & order addition' },
  { id: 5, name: 'Multi-Head Attention', icon: Eye, desc: '3D landscape & causal mask' },
  { id: 6, name: 'Next-Token Sampling', icon: Dice5, desc: 'Temperature, Top-K & Top-P sliders' },
  { id: 7, name: 'Vector Retrieval (RAG)', icon: Search, desc: 'Dense embeddings & 3D matching' },
  { id: 8, name: 'Pipeline Summary', icon: CheckCircle2, desc: 'Full sentence trace & viva notes' },
  { id: 9, name: 'Knowledge Quiz', icon: GraduationCap, desc: '10 MCQs & viva certification badge' }
]

export default function Sidebar({
  activeStage,
  onSelectStage,
  visitedStages,
  isOpenMobile,
  onCloseMobile,
  modelInfo
}) {
  const totalStages = PIPELINE_STAGES.length
  const visitedCount = visitedStages?.length || 1
  const progressPercent = Math.round((visitedCount / totalStages) * 100)

  return (
    <>
      {/* Mobile Backdrop */}
      {isOpenMobile && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 bg-black/60 backdrop-blur-sm z-40 md:hidden animate-fadeIn"
        />
      )}

      {/* Sidebar Container */}
      <aside
        className={`fixed md:sticky top-0 md:top-24 h-screen md:h-[calc(100vh-6rem)] w-68 border-r border-slate-800/80 bg-slate-900/95 md:bg-slate-900/50 backdrop-blur-md p-4 flex flex-col shrink-0 z-50 md:z-30 transition-transform duration-300 ease-in-out ${
          isOpenMobile ? 'translate-x-0' : '-translate-x-full md:translate-x-0'
        }`}
      >
        {/* Progress Tracker Card */}
        <div className="mb-4 p-3 rounded-xl bg-gradient-to-br from-slate-900 to-slate-950 border border-slate-800/80 shadow-sm">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Trophy size={12} className="text-amber-400" />
              <span>Lab Progress</span>
            </span>
            <span className="text-xs font-mono font-bold text-cyan-400">
              {visitedCount}/{totalStages} ({progressPercent}%)
            </span>
          </div>

          <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
            <div
              style={{ width: `${progressPercent}%` }}
              className="h-full bg-gradient-to-r from-cyan-500 to-teal-400 rounded-full transition-all duration-500 shadow-sm shadow-cyan-500/50"
            />
          </div>

          <div className="mt-2 text-[10px] text-slate-500 flex justify-between">
            <span>
              {progressPercent === 100
                ? '🎉 Full Pipeline Explored!'
                : `${totalStages - visitedCount} stages remaining`}
            </span>
          </div>
        </div>

        {/* Stages Navigation */}
        <nav className="space-y-1 flex-1 overflow-y-auto pr-1">
          {PIPELINE_STAGES.map((s) => {
            const Icon = s.icon
            const isActive = activeStage === s.id
            const isVisited = visitedStages?.includes(s.id)

            return (
              <button
                key={s.id}
                onClick={() => {
                  onSelectStage(s.id)
                  if (onCloseMobile) onCloseMobile()
                }}
                className={`w-full flex items-center gap-2.5 p-2 rounded-xl text-left transition-all group relative ${
                  isActive
                    ? 'bg-gradient-to-r from-cyan-500/20 to-teal-500/10 text-white border border-cyan-500/40 shadow-sm shadow-cyan-500/10'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                }`}
              >
                {/* Active Indicator Bar */}
                {isActive && (
                  <div className="absolute left-0 top-1/2 -translate-y-1/2 w-1 h-5 rounded-r bg-cyan-400 shadow-sm shadow-cyan-400" />
                )}

                <div
                  className={`p-1.5 rounded-lg shrink-0 transition-colors ${
                    isActive
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : 'bg-slate-800/80 text-slate-400 group-hover:text-cyan-400'
                  }`}
                >
                  <Icon size={14} />
                </div>

                <div className="flex-1 min-w-0">
                  <div className="text-xs font-semibold truncate flex items-center justify-between">
                    <span>{s.id}. {s.name}</span>
                    {isVisited && !isActive && (
                      <Check size={12} className="text-emerald-400 shrink-0" />
                    )}
                  </div>
                  <div
                    className={`text-[10px] truncate ${
                      isActive ? 'text-cyan-300' : 'text-slate-500'
                    }`}
                  >
                    {s.desc}
                  </div>
                </div>
              </button>
            )
          })}
        </nav>

        {/* Real Model Mini Footer */}
        <div className="mt-3 pt-3 border-t border-slate-800/80 text-[11px] text-slate-400 space-y-1">
          <div className="flex items-center justify-between font-mono text-[10px]">
            <span className="text-slate-400 flex items-center gap-1">
              <Cpu size={12} className="text-cyan-400" />
              <span>{modelInfo?.model_id || 'distilgpt2'}</span>
            </span>
            <span className="text-cyan-400 font-bold">
              {modelInfo?.parameter_count_formatted || '82M'}
            </span>
          </div>
          <div className="text-[10px] text-slate-500 flex justify-between font-mono">
            <span>D={modelInfo?.embedding_dim || 768}</span>
            <span>{modelInfo?.num_layers || 6}L • {modelInfo?.num_heads || 12}H</span>
            <span>|V|={modelInfo?.vocab_size ? `${(modelInfo.vocab_size / 1e3).toFixed(1)}k` : '50k'}</span>
          </div>
        </div>
      </aside>
    </>
  )
}
