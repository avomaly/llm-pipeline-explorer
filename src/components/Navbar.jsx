import React from 'react'
import { Cpu, Sparkles, BookOpen } from 'lucide-react'

export default function Navbar({ activeModel, onModelChange, availableModels }) {
  return (
    <header className="h-16 border-b border-slate-800 bg-slate-900/80 backdrop-blur-md px-6 flex items-center justify-between sticky top-0 z-50">
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center text-xl shadow-lg shadow-indigo-500/25">
          🧠
        </div>
        <div>
          <h1 className="text-lg font-bold bg-gradient-to-r from-white via-slate-200 to-indigo-300 bg-clip-text text-transparent">
            LLM Pipeline Explorer
          </h1>
          <p className="text-xs text-slate-400">Interactive 3D Visualizer & BTech AIML Learning Lab</p>
        </div>
      </div>

      <div className="flex items-center gap-4">
        {/* Model Toggle */}
        <div className="flex items-center gap-2 bg-slate-800/80 px-3 py-1.5 rounded-lg border border-slate-700">
          <span className="text-xs text-slate-400 font-medium">Model:</span>
          <select
            value={activeModel}
            onChange={(e) => onModelChange(e.target.value)}
            className="bg-transparent text-xs font-semibold text-indigo-300 focus:outline-none cursor-pointer"
          >
            {Object.entries(availableModels || {}).map(([key, label]) => (
              <option key={key} value={key} className="bg-slate-900 text-slate-200">
                {label}
              </option>
            ))}
          </select>
        </div>

        {/* Hardware Status Pill */}
        <div className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-medium">
          <Cpu size={14} />
          <span>Local CPU • 100% Free</span>
        </div>
      </div>
    </header>
  )
}
