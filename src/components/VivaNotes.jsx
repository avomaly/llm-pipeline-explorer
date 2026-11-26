import React, { useState } from 'react'
import { GraduationCap, ChevronDown, ChevronUp } from 'lucide-react'

export default function VivaNotes({ title, children }) {
  const [open, setOpen] = useState(false)

  return (
    <div className="glass-card mt-8 overflow-hidden border-indigo-500/30">
      <button
        onClick={() => setOpen(!open)}
        className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-indigo-950/20 transition-colors"
      >
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-indigo-500/20 text-indigo-400">
            <GraduationCap size={20} />
          </div>
          <div>
            <h4 className="font-semibold text-slate-100 text-sm md:text-base">
              {title || 'Explain This: Teaching Notes & Viva Exam Traps'}
            </h4>
            <p className="text-xs text-indigo-300">Click to expand BTech AIML technical explanations & examiner questions</p>
          </div>
        </div>
        <div className="text-slate-400">
          {open ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
        </div>
      </button>

      {open && (
        <div className="px-6 py-5 border-t border-slate-800 text-sm text-slate-300 space-y-4 leading-relaxed bg-slate-900/40">
          {children}
        </div>
      )}
    </div>
  )
}
