import React, { useState, useEffect } from 'react'
import { fetchNextToken, generateStep } from '../api/client'
import VivaNotes from './VivaNotes'
import { Dice5, Play, RefreshCw, Plus } from 'lucide-react'

export default function Stage6NextToken({ activeModel, activePrompt }) {
  const [prompt, setPrompt] = useState(activePrompt || 'The capital of France is')
  const [temperature, setTemperature] = useState(0.7)
  const [topK, setTopK] = useState(10)
  const [topP, setTopP] = useState(0.9)
  const [candidates, setCandidates] = useState([])

  // Step-by-step Generator state
  const [genContext, setGenContext] = useState(activePrompt || 'Once upon a time in a deep forest, a small')
  const [history, setHistory] = useState([])
  const [generating, setGenerating] = useState(false)

  useEffect(() => {
    handleFetchDistribution()
  }, [activeModel, temperature, topK, topP])

  useEffect(() => {
    if (activePrompt) {
      setPrompt(activePrompt)
      setGenContext(activePrompt)
    }
  }, [activePrompt])

  const handleFetchDistribution = async () => {
    if (!prompt.trim()) return
    try {
      const res = await fetchNextToken({
        model_id: activeModel,
        prompt: prompt,
        temperature: temperature,
        top_k: topK,
        top_p: topP
      })
      setCandidates(res.candidates || [])
    } catch (err) {
      console.error(err)
    }
  }

  const handleStep = async () => {
    setGenerating(true)
    try {
      const res = await generateStep({
        model_id: activeModel,
        context: genContext,
        temperature: temperature
      })
      setGenContext(res.updated_context)
      setHistory((prev) => [
        ...prev,
        {
          step: prev.length + 1,
          token: res.next_token,
          id: res.token_id,
          prob: `${(res.probability * 100).toFixed(1)}%`
        }
      ])
    } catch (err) {
      console.error(err)
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>🎲 Stage 6: Next-Token Prediction & Interactive Sampling</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Language models generate text token by token. The final hidden state is projected to vocabulary logits and reshaped via Temperature, Top-K, and Top-P.
        </p>
      </div>

      {/* Probability Shaper */}
      <div className="glass-card p-5 space-y-4">
        <div>
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">Prompt Prefix</label>
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full mt-1.5 bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white font-mono"
          />
        </div>

        {/* Sliders */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="text-xs text-slate-400">Temperature (T): {temperature}</label>
            <input
              type="range"
              min="0.1"
              max="2.0"
              step="0.05"
              value={temperature}
              onChange={(e) => setTemperature(parseFloat(e.target.value))}
              className="w-full mt-1 accent-indigo-500 cursor-pointer"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400">Top-K Filter: {topK}</label>
            <input
              type="range"
              min="0"
              max="50"
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value))}
              className="w-full mt-1 accent-indigo-500 cursor-pointer"
            />
          </div>
          <div>
            <label className="text-xs text-slate-400">Top-P (Nucleus): {topP}</label>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.05"
              value={topP}
              onChange={(e) => setTopP(parseFloat(e.target.value))}
              className="w-full mt-1 accent-indigo-500 cursor-pointer"
            />
          </div>
        </div>

        {/* Candidate Probabilities */}
        <div className="pt-2">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 mb-2">
            Top Next-Token Candidates (Live Softmax Distribution):
          </h4>
          <div className="space-y-1.5">
            {candidates.map((c, i) => (
              <div key={i} className="flex items-center gap-3 text-xs font-mono">
                <span className="w-24 text-right font-bold text-indigo-300 truncate">'{c.token}'</span>
                <div className="flex-1 bg-slate-900 rounded-full h-5 overflow-hidden border border-slate-800">
                  <div
                    style={{ width: `${c.probability * 100}%` }}
                    className="h-full bg-gradient-to-r from-indigo-500 to-violet-500 rounded-full transition-all duration-300"
                  />
                </div>
                <span className="w-16 text-slate-400 font-semibold">{c.percentage}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Step-by-Step Generator */}
      <div className="glass-card p-5 space-y-4">
        <h3 className="text-sm font-bold text-slate-200">
          Autoregressive Step-by-Step Generator
        </h3>
        <div className="p-3 bg-slate-900 rounded-xl border border-slate-800 font-mono text-xs text-slate-200 leading-relaxed min-h-[60px]">
          {genContext}
        </div>

        <div className="flex gap-3">
          <button
            onClick={handleStep}
            disabled={generating}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition-all shadow-md shadow-emerald-600/30"
          >
            {generating ? <RefreshCw size={14} className="animate-spin" /> : <Plus size={14} />}
            <span>Generate Next Token</span>
          </button>
          <button
            onClick={() => {
              setGenContext('Once upon a time in a deep forest, a small')
              setHistory([])
            }}
            className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-300"
          >
            Reset Context
          </button>
        </div>

        {history.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="p-2">Step</th>
                  <th className="p-2">Sampled Token</th>
                  <th className="p-2">Token ID</th>
                  <th className="p-2">Probability</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {history.map((h) => (
                  <tr key={h.step}>
                    <td className="p-2 text-slate-500">#{h.step}</td>
                    <td className="p-2 font-bold text-emerald-400">'{h.token}'</td>
                    <td className="p-2 text-slate-300">{h.id}</td>
                    <td className="p-2 text-indigo-400">{h.prob}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Viva Notes */}
      <VivaNotes title="Explain This: Temperature & Nucleus Sampling (Viva Notes)">
        <div className="space-y-3 text-xs">
          <p>
            • <strong>Why Temperature on Logits?</strong> Dividing logits by T before softmax modifies the entropy of the probability distribution. Low T approaching 0 collapses into greedy search (deterministic), while high T &gt; 1 flattens the distribution into creative chaos.
          </p>
          <p>
            • <strong>Nucleus (Top-P) vs Top-K:</strong> Top-K uses a static count K. Top-P dynamically adjusts the pool size to encompass probability mass P — shrinking to 1-2 words in predictable contexts and expanding in creative ones.
          </p>
        </div>
      </VivaNotes>
    </div>
  )
}
