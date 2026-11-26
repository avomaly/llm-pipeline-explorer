// API Client wrapper for LLM Pipeline Explorer

const BASE_URL = import.meta.env.VITE_API_URL || '' // Uses VITE_API_URL if defined, otherwise Vite proxy to http://localhost:8000

export async function fetchConfig() {
  const res = await fetch(`${BASE_URL}/api/config`)
  if (!res.ok) throw new Error('Failed to fetch config')
  return res.json()
}

export async function fetchModelInfo(modelId = 'distilgpt2') {
  const res = await fetch(`${BASE_URL}/api/model-info?model_id=${encodeURIComponent(modelId)}`)
  if (!res.ok) throw new Error('Failed to fetch model info')
  return res.json()
}

export async function checkHealth() {
  try {
    const res = await fetch(`${BASE_URL}/api/health`, { signal: AbortSignal.timeout(3000) })
    return res.ok
  } catch {
    return false
  }
}

export async function tokenizeText(text, modelId) {
  const res = await fetch(`${BASE_URL}/api/tokenize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model_id: modelId })
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Tokenize failed')
  return res.json()
}

export async function runBpeMerge(preset, numMerges, testWord) {
  const res = await fetch(`${BASE_URL}/api/bpe-merge`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ preset, num_merges: numMerges, test_word: testWord })
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'BPE failed')
  return res.json()
}

export async function fetchEmbeddings(text, modelId, compareSentence) {
  const res = await fetch(`${BASE_URL}/api/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model_id: modelId, compare_sentence: compareSentence })
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Embeddings failed')
  return res.json()
}

export async function fetchSemantic3D(params) {
  const res = await fetch(`${BASE_URL}/api/embeddings-3d`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || '3D Embeddings failed')
  return res.json()
}

export async function fetchPositional(params) {
  const res = await fetch(`${BASE_URL}/api/positional`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Positional failed')
  return res.json()
}

export async function fetchAttention(params) {
  const res = await fetch(`${BASE_URL}/api/attention`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Attention failed')
  return res.json()
}

export async function fetchNextToken(params) {
  const res = await fetch(`${BASE_URL}/api/next-token`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Next token failed')
  return res.json()
}

export async function generateStep(params) {
  const res = await fetch(`${BASE_URL}/api/generate-step`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Generate step failed')
  return res.json()
}

export async function runRetrieval(params) {
  const res = await fetch(`${BASE_URL}/api/retrieval`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Retrieval failed')
  return res.json()
}

export async function fetchPipelineTrace(sentence, modelId) {
  const res = await fetch(`${BASE_URL}/api/pipeline-trace`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sentence, model_id: modelId })
  })
  if (!res.ok) throw new Error((await res.json()).detail || 'Pipeline trace failed')
  return res.json()
}
