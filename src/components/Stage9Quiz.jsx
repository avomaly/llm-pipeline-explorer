import React, { useState } from 'react'
import {
  Trophy,
  CheckCircle2,
  XCircle,
  RotateCcw,
  Award,
  HelpCircle,
  ArrowRight,
  Sparkles
} from 'lucide-react'
import VivaNotes from './VivaNotes'

const QUIZ_QUESTIONS = [
  {
    id: 1,
    question: "What is the base alphabet size of GPT-2's Byte-Level BPE tokenizer?",
    options: [
      "256 fundamental UTF-8 byte values (0x00 to 0xFF)",
      "149,000 Unicode characters",
      "50,257 full English words",
      "26 lowercase ASCII English letters"
    ],
    correct: 0,
    explanation: "GPT-2 treats text as a sequence of raw UTF-8 bytes. The base vocabulary consists strictly of the 256 distinct byte values, ensuring any text in the world can be encoded without an <UNK> token."
  },
  {
    id: 2,
    question: "Why does GPT-2's Byte-Level BPE have a zero Out-Of-Vocabulary (OOV) guarantee?",
    options: [
      "Because its vocabulary contains every word in the Oxford English Dictionary",
      "Because any Unicode character or emoji can always be decomposed into 1 to 4 UTF-8 bytes",
      "Because unknown words are automatically translated by an external dictionary",
      "Because it skips rare characters during tokenization"
    ],
    correct: 1,
    explanation: "UTF-8 encodes every possible Unicode code point using 1 to 4 bytes. Since GPT-2's base alphabet includes all 256 bytes, every conceivable string can be segmented into known byte tokens."
  },
  {
    id: 3,
    question: "Are the initial token embeddings (W_E matrix) in an LLM contextual or context-free?",
    options: [
      "Context-free: The token 'apple' has the exact same vector before self-attention blocks",
      "Contextual: The embedding table dynamically changes based on surrounding words",
      "Bidirectional: It depends on whether the model is trained with AdamW",
      "Syntactic: Only verbs are contextual; nouns are static"
    ],
    correct: 0,
    explanation: "The initial embedding matrix W_E is a static lookup table. Initial token vectors are completely context-free. They only become contextual after passing through the Transformer's self-attention blocks."
  },
  {
    id: 4,
    question: "Why do we divide QK^T by √d_k in the scaled dot-product attention formula?",
    options: [
      "To convert dot products from floating-point numbers to integers",
      "To prevent dot product variance from scaling with d_k, which pushes Softmax into flat vanishing-gradient regions",
      "To enforce causal lower-triangular masking",
      "To normalize the query vector length to 1.0"
    ],
    correct: 1,
    explanation: "The dot product of two d_k-dimensional random vectors has variance d_k. For large dimensions (e.g. 64), huge values push Softmax into saturation regions with near-zero gradients. Dividing by √d_k restores unit variance."
  },
  {
    id: 5,
    question: "What is the primary function of the lower-triangular Causal Mask in GPT models?",
    options: [
      "It speeds up GPU matrix multiplication by setting half the matrix to zero",
      "It prevents autoregressive tokens from attending to future tokens by setting future positions to -∞",
      "It compresses the embedding dimension by 50%",
      "It prevents punctuation tokens from receiving attention"
    ],
    correct: 1,
    explanation: "In autoregressive decoders, tokens must predict the future without cheating. The causal mask sets future positions to -∞, ensuring Softmax outputs strictly 0 probability (e^-∞ = 0) for future tokens."
  },
  {
    id: 6,
    question: "Why is Positional Encoding necessary in Transformer models?",
    options: [
      "Because self-attention is permutation-invariant and cannot distinguish word order without it",
      "Because GPUs can only process sequential data with timestamps",
      "Because BPE tokenizers strip whitespace from text",
      "Because vocabulary matrices must be square"
    ],
    correct: 0,
    explanation: "Unlike RNNs, self-attention processes all tokens in parallel using set operations that are permutation invariant. Without positional encoding, 'dog bites man' and 'man bites dog' would produce identical initial representations."
  },
  {
    id: 7,
    question: "In dense embedding spaces, why does vector arithmetic like (v_king - v_man + v_woman ≈ v_queen) work?",
    options: [
      "Because neural networks explicitly memorize dictionary definitions as linear equations",
      "Because relational concepts (like gender or tense) form roughly parallel linear directional offset vectors in the manifold",
      "Because the cosine similarity between any three words is always constant",
      "Because WordNet trees are directly embedded into the weights"
    ],
    correct: 1,
    explanation: "Training language models on text co-occurrences aligns semantic relationships along consistent linear axes. Gender difference (man ➔ king) translates parallel to (woman ➔ queen)."
  },
  {
    id: 8,
    question: "What happens to the next-token probability distribution when Temperature (T) approaches 0?",
    options: [
      "It flattens toward a uniform random distribution",
      "It collapses toward an argmax one-hot vector (Greedy Search: 100% deterministic)",
      "It causes an immediate division-by-zero crash in the GPU",
      "It doubles the vocabulary candidate set"
    ],
    correct: 1,
    explanation: "In Softmax P(w_i) = exp(z_i / T) / Σ exp(z_j / T), as T ➔ 0, the gap between the highest logit and other logits approaches infinity, concentrating 100% of probability onto the top token."
  },
  {
    id: 9,
    question: "How does Nucleus (Top-P) sampling differ from standard Top-K sampling?",
    options: [
      "Top-K uses probabilities while Top-P uses raw unnormalized logits",
      "Top-P dynamically adapts the candidate pool size to encompass cumulative probability mass P, while Top-K uses a rigid fixed number",
      "Top-P only operates on punctuation tokens",
      "Top-K is non-deterministic while Top-P is always greedy"
    ],
    correct: 1,
    explanation: "In constrained contexts ('The capital of France is ___'), Top-P shrinks the candidate set to 1-2 words. In open creative contexts, it expands. Top-K rigidly keeps K words regardless of certainty."
  },
  {
    id: 10,
    question: "In Retrieval-Augmented Generation (RAG), what is the key latency advantage of Bi-Encoders?",
    options: [
      "They embed documents offline, allowing sub-millisecond inner-product search across millions of chunks",
      "They completely eliminate the need for an LLM generator",
      "They perform full cross-attention between every query word and document word",
      "They only retrieve documents written in Python"
    ],
    correct: 0,
    explanation: "Bi-encoders encode documents and queries independently into fixed-dimensional vectors. Documents are pre-indexed offline, enabling lightning-fast vector distance search without running deep transformer layers at query time."
  }
]

export default function Stage9Quiz() {
  const [answers, setAnswers] = useState({})
  const [submitted, setSubmitted] = useState(false)

  const handleSelect = (qId, optionIdx) => {
    if (submitted) return
    setAnswers({ ...answers, [qId]: optionIdx })
  }

  const handleGrade = () => {
    setSubmitted(true)
  }

  const handleReset = () => {
    setAnswers({})
    setSubmitted(false)
  }

  const answeredCount = Object.keys(answers).length
  const totalQuestions = QUIZ_QUESTIONS.length

  const score = QUIZ_QUESTIONS.reduce((acc, q) => {
    return acc + (answers[q.id] === q.correct ? 1 : 0)
  }, 0)

  const percentage = Math.round((score / totalQuestions) * 100)

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl md:text-2xl font-bold text-white flex items-center gap-2">
          <span>🎓 Stage 9: LLM Architecture Knowledge Quiz</span>
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Test your mastery of tokenizers, embedding matrices, 3D geometry, self-attention, sampling, and RAG. Earn your certification badge!
        </p>
      </div>

      {/* Progress / Score Card */}
      <div className="glass-card p-5 flex flex-col sm:flex-row items-center justify-between gap-4">
        <div>
          <span className="text-xs uppercase font-bold tracking-wider text-slate-400">
            {submitted ? 'Final Quiz Results' : 'Quiz Progress'}
          </span>
          <div className="text-2xl font-bold text-white mt-0.5 flex items-center gap-2">
            {submitted ? (
              <>
                <span className="text-cyan-400">{score} / {totalQuestions}</span>
                <span className="text-sm font-normal text-slate-400">({percentage}%)</span>
              </>
            ) : (
              <>
                <span>{answeredCount} of {totalQuestions} Answered</span>
              </>
            )}
          </div>
        </div>

        {submitted ? (
          <div className="flex items-center gap-3">
            {/* Certification Badge */}
            <div className={`p-3 rounded-xl border flex items-center gap-2.5 shadow-lg ${
              score >= 9
                ? 'bg-amber-500/15 border-amber-500/40 text-amber-300 shadow-amber-500/10'
                : score >= 7
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300 shadow-cyan-500/10'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}>
              <Award size={24} className={score >= 9 ? 'text-amber-400' : 'text-cyan-400'} />
              <div>
                <div className="text-xs font-bold">
                  {score >= 9
                    ? '🏆 Master Transformer Architect'
                    : score >= 7
                    ? '🥈 Senior AI Engineer'
                    : '🥉 AIML Explorer'}
                </div>
                <div className="text-[10px] opacity-80">Viva Ready Certified</div>
              </div>
            </div>

            <button
              onClick={handleReset}
              className="btn-secondary text-xs"
            >
              <RotateCcw size={14} />
              <span>Retake Quiz</span>
            </button>
          </div>
        ) : (
          <button
            onClick={handleGrade}
            disabled={answeredCount === 0}
            className="btn-primary text-xs"
          >
            <span>Submit Quiz & View Score</span>
            <ArrowRight size={14} />
          </button>
        )}
      </div>

      {/* Questions List */}
      <div className="space-y-4">
        {QUIZ_QUESTIONS.map((q, idx) => {
          const selected = answers[q.id]
          const isCorrect = selected === q.correct

          return (
            <div
              key={q.id}
              className={`theme-card p-5 space-y-3 transition-colors ${
                submitted
                  ? isCorrect
                    ? 'border-emerald-500/50 bg-emerald-950/10'
                    : 'border-rose-500/50 bg-rose-950/10'
                  : ''
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <h4 className="text-sm font-semibold text-white">
                  <span className="text-cyan-400 font-mono mr-2">Q{idx + 1}.</span>
                  {q.question}
                </h4>
                {submitted && (
                  <div>
                    {isCorrect ? (
                      <CheckCircle2 size={18} className="text-emerald-400 shrink-0" />
                    ) : (
                      <XCircle size={18} className="text-rose-400 shrink-0" />
                    )}
                  </div>
                )}
              </div>

              {/* Options */}
              <div className="grid grid-cols-1 gap-2 pt-1">
                {q.options.map((opt, optIdx) => {
                  const isThisSelected = selected === optIdx
                  const isThisCorrect = optIdx === q.correct

                  let optionStyle = 'bg-slate-900/60 border-slate-800 text-slate-300 hover:bg-slate-800/80 hover:text-white'

                  if (submitted) {
                    if (isThisCorrect) {
                      optionStyle = 'bg-emerald-500/20 border-emerald-500 text-emerald-300 font-semibold'
                    } else if (isThisSelected && !isThisCorrect) {
                      optionStyle = 'bg-rose-500/20 border-rose-500 text-rose-300 font-semibold'
                    } else {
                      optionStyle = 'bg-slate-900/30 border-slate-800/40 text-slate-500'
                    }
                  } else if (isThisSelected) {
                    optionStyle = 'bg-cyan-500/20 border-cyan-500 text-cyan-300 font-semibold'
                  }

                  return (
                    <button
                      key={optIdx}
                      onClick={() => handleSelect(q.id, optIdx)}
                      disabled={submitted}
                      className={`w-full text-left p-3 rounded-xl border text-xs transition-all flex items-center justify-between ${optionStyle}`}
                    >
                      <span>{opt}</span>
                      <span className="text-[10px] font-mono opacity-50 ml-2">
                        {String.fromCharCode(65 + optIdx)}
                      </span>
                    </button>
                  )
                })}
              </div>

              {/* Submitted Explanation */}
              {submitted && (
                <div className="p-3 rounded-xl bg-slate-900 border border-slate-800 text-xs text-slate-300 space-y-1">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1">
                    <Sparkles size={11} />
                    <span>Technical Explanation</span>
                  </span>
                  <p className="leading-relaxed">{q.explanation}</p>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
