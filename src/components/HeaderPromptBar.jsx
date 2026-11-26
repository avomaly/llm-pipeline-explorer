import React, { useState } from 'react'
import {
  Sparkles,
  Sun,
  Moon,
  Info,
  Menu,
  ChevronDown,
  RefreshCw,
  Send,
  Zap
} from 'lucide-react'

export const PROMPT_PRESETS = [
  {
    id: 'plain',
    label: '📄 Plain Sentence',
    text: 'The quick brown fox jumps over the lazy dog.'
  },
  {
    id: 'rare',
    label: '🔤 Rare & Morphological',
    text: 'Antidisestablishmentarianism, unfriendliness, and transformerization are intriguing.'
  },
  {
    id: 'emoji',
    label: '🤖 Emojis & Symbols',
    text: 'Artificial Intelligence & Large Language Models in 2026! 🚀🤖✨'
  },
  {
    id: 'code',
    label: '💻 Python Code',
    text: 'def attention(Q, K, V):\n    return softmax(Q @ K.T / sqrt(d_k)) @ V'
  },
  {
    id: 'multilingual',
    label: '🌍 Multilingual Sentence',
    text: 'Transformers transform text: Les modèles de langage comprennent le monde. 🌍'
  }
]

export default function HeaderPromptBar({
  activePrompt,
  onPromptChange,
  activeModel,
  onModelChange,
  availableModels,
  onOpenModelInfo,
  theme,
  onToggleTheme,
  onOpenPipelineTrace,
  backendOnline,
  onToggleSidebarMobile,
  isTracing
}) {
  const [isDropdownOpen, setIsDropdownOpen] = useState(false)

  return (
    <header className="border-b border-slate-800/80 bg-slate-900/90 backdrop-blur-md sticky top-0 z-40 transition-colors">
      {/* Top Navbar Row */}
      <div className="h-15 px-4 md:px-6 flex items-center justify-between gap-3 border-b border-slate-800/40">
        <div className="flex items-center gap-3">
          {/* Mobile Menu Toggle */}
          <button
            onClick={onToggleSidebarMobile}
            className="md:hidden p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            title="Toggle Menu"
          >
            <Menu size={18} />
          </button>

          {/* Logo & Brand Identity */}
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-cyan-500 to-teal-400 flex items-center justify-center text-lg shadow-md shadow-cyan-500/20">
              🧠
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-sm md:text-base text-white tracking-tight">
                  LLM Pipeline Explorer
                </span>
                <span className="hidden sm:inline-block text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                  Lab v2.0
                </span>
              </div>
              <p className="hidden md:block text-[11px] text-slate-400 -mt-0.5">
                Stage-by-stage neural language model architecture visualizer
              </p>
            </div>
          </div>
        </div>

        {/* Right Action Controls */}
        <div className="flex items-center gap-2.5">
          {/* Model Selector Pill */}
          <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800/90 border border-slate-700 text-xs">
            <span className="text-[11px] text-slate-400 font-medium">Model:</span>
            <select
              value={activeModel}
              onChange={(e) => onModelChange(e.target.value)}
              className="bg-transparent text-xs font-semibold text-cyan-400 focus:outline-none cursor-pointer"
            >
              {Object.entries(availableModels || {}).map(([key, label]) => (
                <option key={key} value={key} className="bg-slate-900 text-slate-200">
                  {key}
                </option>
              ))}
            </select>
          </div>

          {/* Model Info Spec Button */}
          <button
            onClick={onOpenModelInfo}
            className="btn-secondary text-xs px-2.5 py-1.5"
            title="View Real PyTorch Model Architecture & Parameters"
          >
            <Info size={14} className="text-cyan-400" />
            <span className="hidden lg:inline text-[11px]">Model Specs</span>
          </button>

          {/* Backend Status Indicator */}
          <div
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border ${
              backendOnline
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                : 'bg-rose-500/10 border-rose-500/30 text-rose-400 animate-pulse'
            }`}
            title={backendOnline ? 'FastAPI Backend Online' : 'FastAPI Backend Disconnected'}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${backendOnline ? 'bg-emerald-400' : 'bg-rose-400'}`} />
            <span className="hidden sm:inline">{backendOnline ? 'CPU Ready' : 'Offline'}</span>
          </div>

          {/* Light / Dark Mode Toggle */}
          <button
            onClick={onToggleTheme}
            className="p-2 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 hover:text-white transition-colors border border-slate-700"
            title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} Mode`}
          >
            {theme === 'dark' ? <Sun size={15} className="text-amber-300" /> : <Moon size={15} className="text-indigo-400" />}
          </button>
        </div>
      </div>

      {/* Global "Active Prompt" Bar */}
      <div className="px-4 md:px-6 py-2.5 bg-slate-950/60 border-t border-slate-800/40 flex flex-col md:flex-row items-stretch md:items-center gap-2.5">
        <div className="flex items-center gap-2 shrink-0">
          <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-cyan-400">
            <Zap size={14} />
            <span>Active Prompt</span>
          </div>

          {/* Preset Selector Dropdown */}
          <div className="relative">
            <button
              onClick={() => setIsDropdownOpen(!isDropdownOpen)}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 flex items-center gap-1.5 transition-colors"
            >
              <span>Presets</span>
              <ChevronDown size={13} className="text-slate-400" />
            </button>

            {isDropdownOpen && (
              <div className="absolute left-0 mt-1.5 w-64 theme-card p-1.5 z-50 shadow-2xl border-cyan-500/30 animate-fadeIn">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 px-2 py-1 block">
                  Select Educational Preset
                </span>
                {PROMPT_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    onClick={() => {
                      onPromptChange(p.text)
                      setIsDropdownOpen(false)
                    }}
                    className="w-full text-left p-2 rounded-lg text-xs hover:bg-cyan-500/10 hover:text-cyan-300 transition-colors flex items-center justify-between text-slate-200"
                  >
                    <span>{p.label}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Global Input Bar */}
        <div className="flex-1 relative flex items-center">
          <input
            type="text"
            value={activePrompt}
            onChange={(e) => onPromptChange(e.target.value)}
            placeholder="Type any prompt... All 8 stages will update synchronously"
            className="w-full theme-input py-1.5 pl-3 pr-20 text-xs font-mono"
          />
          <div className="absolute right-2.5 text-[10px] text-slate-400 font-mono pointer-events-none">
            {activePrompt.length} chars
          </div>
        </div>

        {/* Trace Pipeline Animation Button */}
        <button
          onClick={onOpenPipelineTrace}
          className="btn-primary text-xs py-1.5 px-3.5 shrink-0"
          title="Watch this prompt flow through all 6 LLM stages in an animated walkthrough"
        >
          <Sparkles size={14} className="text-white animate-pulse" />
          <span>Trace Pipeline</span>
        </button>
      </div>
    </header>
  )
}
