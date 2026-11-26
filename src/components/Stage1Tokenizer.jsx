import React, { useState, useEffect } from 'react'
import { tokenizeText, runBpeMerge } from '../api/client'
import VivaNotes from './VivaNotes'
import { Sparkles, ArrowRight, Play, RefreshCw } from 'lucide-react'

export default function Stage1Tokenizer({ activeModel, sampleTexts, bpePresets, activePrompt }) {
  const [inputText, setInputText] = useState(activePrompt || sampleTexts?.['Standard Sentence'] || 'The quick brown fox jumps over the lazy dog.')
  const [tokenData, setTokenData] = useState(null)
  const [loading, setLoading] = useState(false)

  // BPE Lab State
  const [bpePreset, setBpePreset] = useState(bpePresets?.[0] || 'Morphology (low / new / wide)')
  const [numMerges, setNumMerges] = useState(6)
  const [testWord, setTestWord] = useState('lowest')
  const [bpeResult, setBpeResult] = useState(null)

  useEffect(() => {
    handleTokenize()
  }, [activeModel])

  useEffect(() => {
    if (activePrompt) {
      setInputText(activePrompt)
      handleTokenize(activePrompt)
    }
  }, [activePrompt])

  useEffect(() => {
    handleRunBpe()
  }, [bpePreset, numMerges])

  const handleTokenize = async (overrideText) => {
    const textToRun = overrideText !== undefined ? overrideText : inputText
    if (!textToRun.trim()) return
    setLoading(true)
    try {
      const data = await tokenizeText(textToRun, activeModel)
      setTokenData(data)
    } catch (err) {
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const handleRunBpe = async () => {
    try {
      const res = await runBpeMerge(bpePreset, numMerges, testWord)
      setBpeResult(res)
    } catch (err) {
      console.error(err)
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>🧩 Stage 1: Tokenization — From Characters to Discrete Symbols</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Neural networks cannot process raw characters. The tokenizer maps continuous text into a sequence of discrete numeric <strong>Token IDs</strong> using subword Byte-Pair Encoding.
        </p>
      </div>

      {/* Input Section */}
      <div className="glass-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Enter Input Text
          </label>
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-400">Presets:</span>
            <select
              onChange={(e) => {
                const val = sampleTexts[e.target.value]
                setInputText(val)
                handleTokenize(val)
              }}
              className="bg-slate-800 border border-slate-700 text-xs rounded-lg px-2.5 py-1 text-slate-200 focus:outline-none"
            >
              {Object.keys(sampleTexts || {}).map((k) => (
                <option key={k} value={k}>{k}</option>
              ))}
            </select>
          </div>
        </div>

        <textarea
          rows={3}
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          placeholder="Type or paste any text to tokenize..."
          className="w-full bg-slate-900/90 border border-slate-700 rounded-xl p-3 text-sm text-slate-100 focus:outline-none focus:border-indigo-500 font-mono"
        />

        <div className="flex justify-end">
          <button
            onClick={() => handleTokenize()}
            disabled={loading}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white shadow-md shadow-indigo-600/30 transition-all"
          >
            {loading ? <RefreshCw size={14} className="animate-spin" /> : <Play size={14} />}
            <span>Tokenize Text</span>
          </button>
        </div>
      </div>

      {/* Visual Token Stream */}
      {tokenData && (
        <div className="space-y-6">
          <div className="glass-card p-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-200">
                Active Tokenizer Stream ({activeModel}):
              </h3>
              <div className="flex items-center gap-4 text-xs text-slate-400">
                <span>Tokens: <strong className="text-indigo-400">{tokenData.gpt2.token_count}</strong></span>
                <span>Chars: <strong className="text-slate-200">{tokenData.char_count}</strong></span>
                <span>Chars/Token: <strong className="text-emerald-400">{tokenData.gpt2.chars_per_token}</strong></span>
                <span>Vocab: <strong className="text-slate-200">{tokenData.gpt2.vocab_size.toLocaleString()}</strong></span>
              </div>
            </div>

            {/* Token Badges */}
            <div className="bg-slate-900/90 p-4 rounded-xl border border-slate-800 flex flex-wrap gap-2 leading-relaxed">
              {tokenData.gpt2.tokens.map((t) => (
                <div
                  key={t.index}
                  title={`Index: #${t.index}\nToken ID: ${t.token_id}\nRaw string: '${t.raw_str}'\nBytes: ${t.bytes_hex}`}
                  style={{
                    backgroundColor: t.color.bg,
                    borderColor: t.color.border,
                    color: t.color.text
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-bold font-mono cursor-pointer shadow-sm hover:scale-105 transition-transform"
                >
                  <span className="opacity-70 text-[10px]">#{t.index}</span>
                  <span>{t.token_str}</span>
                  <span
                    style={{ backgroundColor: t.color.border }}
                    className="text-[10px] text-white px-1.5 py-0.2 rounded font-normal"
                  >
                    {t.token_id}
                  </span>
                </div>
              ))}
            </div>
            <p className="text-[11px] text-slate-500 mt-2">
              💡 Hover over any token chip to inspect its Token ID, character length, and hexadecimal UTF-8 bytes. The <code>␣</code> symbol marks leading whitespace.
            </p>
          </div>

          {/* 3-Way Tokenizer Comparison */}
          <div className="glass-card p-5">
            <h3 className="text-sm font-bold text-slate-200 mb-3">
              Side-by-Side Tokenizer Comparison (Compression Efficiency)
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* GPT-2 */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-indigo-400">1. GPT-2 / DistilGPT2</span>
                  <span className="text-[10px] text-slate-400">Byte-Level BPE</span>
                </div>
                <div className="flex gap-4 text-xs">
                  <span>Tokens: <b>{tokenData.gpt2.token_count}</b></span>
                  <span>Ratio: <b>{tokenData.gpt2.chars_per_token} c/t</b></span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-950 font-mono text-xs text-slate-300 break-all leading-relaxed">
                  {tokenData.gpt2.tokens.map((t) => t.token_str).join(' | ')}
                </div>
              </div>

              {/* Tiktoken */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-emerald-400">2. Tiktoken (cl100k_base)</span>
                  <span className="text-[10px] text-slate-400">GPT-4 Vocab (100k)</span>
                </div>
                <div className="flex gap-4 text-xs">
                  <span>Tokens: <b>{tokenData.tiktoken.token_count}</b></span>
                  <span>Ratio: <b>{tokenData.tiktoken.chars_per_token} c/t</b></span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-950 font-mono text-xs text-slate-300 break-all leading-relaxed">
                  {tokenData.tiktoken.tokens.join(' | ')}
                </div>
              </div>

              {/* BERT */}
              <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-amber-400">3. BERT (WordPiece)</span>
                  <span className="text-[10px] text-slate-400">WordPiece (30k)</span>
                </div>
                <div className="flex gap-4 text-xs">
                  <span>Tokens: <b>{tokenData.bert.token_count}</b></span>
                  <span>Ratio: <b>{tokenData.bert.chars_per_token} c/t</b></span>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-950 font-mono text-xs text-slate-300 break-all leading-relaxed">
                  {tokenData.bert.tokens.join(' | ')}
                </div>
              </div>
            </div>
          </div>

          {/* Interactive BPE Merge Simulator */}
          <div className="glass-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-bold text-slate-200">
                  Interactive BPE Merge Simulator (Algorithm Walkthrough)
                </h3>
                <p className="text-xs text-slate-400">
                  BPE starts with single characters, finds the most frequent adjacent pair, and iteratively merges them into subwords.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-400">Corpus:</span>
                <select
                  value={bpePreset}
                  onChange={(e) => setBpePreset(e.target.value)}
                  className="bg-slate-800 border border-slate-700 text-xs rounded-lg px-2.5 py-1 text-slate-200"
                >
                  {(bpePresets || []).map((p) => (
                    <option key={p} value={p}>{p}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="flex items-center gap-4">
              <span className="text-xs text-slate-300 font-medium whitespace-nowrap">
                Merges (K = {numMerges}):
              </span>
              <input
                type="range"
                min="1"
                max="12"
                value={numMerges}
                onChange={(e) => setNumMerges(parseInt(e.target.value))}
                className="w-full accent-indigo-500 cursor-pointer"
              />
            </div>

            {bpeResult && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Step History */}
                <div className="p-3 bg-slate-900/80 rounded-xl border border-slate-800 space-y-2">
                  <span className="text-xs font-semibold text-indigo-300">Step-by-Step Learned Merges:</span>
                  <div className="max-h-48 overflow-y-auto space-y-1 font-mono text-xs">
                    {bpeResult.learned_merges.map((m) => (
                      <div key={m.step} className="p-1.5 rounded bg-slate-950 flex items-center justify-between text-slate-300">
                        <span>#{m.step}: ('{m.pair[0]}', '{m.pair[1]}') ➔ <b>'{m.new_token}'</b></span>
                        <span className="text-[10px] text-slate-500">freq: {m.frequency}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Unseen Word Test */}
                <div className="p-3 bg-slate-900/80 rounded-xl border border-slate-800 space-y-3">
                  <span className="text-xs font-semibold text-emerald-300">Test Unseen Word Segmentation:</span>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={testWord}
                      onChange={(e) => setTestWord(e.target.value)}
                      placeholder="e.g. lowest, newest"
                      className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs text-white"
                    />
                    <button
                      onClick={handleRunBpe}
                      className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
                    >
                      Segment
                    </button>
                  </div>

                  <div className="p-2.5 bg-slate-950 rounded-lg font-mono text-xs text-emerald-400">
                    Segmented: {bpeResult.segmented_test_word?.join(' + ') || 'None'}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Final Subword Vocabulary Size: <strong>{bpeResult.final_vocabulary?.length}</strong>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Teaching & Viva Layer */}
      <VivaNotes title="Explain This: Why Subword Tokenization Matters (Viva Notes)">
        <div className="space-y-4">
          <div>
            <h5 className="font-semibold text-indigo-300 mb-1">1. The Tokenization Spectrum</h5>
            <p className="text-xs text-slate-300">
              • <strong>Character-level:</strong> Tiny vocabulary (~256 symbols), zero OOV, but sequence length multiplies by 4-5x, blowing up the quadratic $O(N^2)$ self-attention matrix cost.<br/>
              • <strong>Word-level:</strong> Intuitive, but vocabulary balloons to millions of words and cannot handle typos or new inflections.<br/>
              • <strong>Subword (BPE):</strong> The optimal Pareto trade-off: frequent words remain whole (`the`, `dog`), while rare words segment into sensible morphemes (`un-`, `flap-`, `pable`).
            </p>
          </div>
          <div>
            <h5 className="font-semibold text-indigo-300 mb-1">2. Byte-Level BPE (GPT-2's Zero OOV Guarantee)</h5>
            <p className="text-xs text-slate-300">
              GPT-2 treats text as a sequence of raw UTF-8 bytes. The base vocabulary consists strictly of the 256 byte values ($0x00 \dots 0xFF$). Because any character, emoji, or language can be expressed in 1 to 4 UTF-8 bytes, GPT-2 never needs an <code>&lt;UNK&gt;</code> token.
            </p>
          </div>
          <div>
            <h5 className="font-semibold text-indigo-300 mb-1">3. Viva Trap: What does the <code>Ġ</code> character mean?</h5>
            <p className="text-xs text-slate-300">
              <code>Ġ</code> (Unicode U+0120) is Hugging Face's placeholder for a <strong>leading whitespace</strong>. GPT-2 attaches spaces to the start of the subsequent token (e.g. <code>' fox'</code> ➔ <code>Ġfox</code>), preserving whitespace without an explicit space token.
            </p>
          </div>
        </div>
      </VivaNotes>
    </div>
  )
}
