# LLM Pipeline Explorer 🧠
An interactive full-stack application visualizing what happens to text inside a Large Language Model stage-by-stage, with 3D visuals, mathematical explanations, and viva-ready notes.

Built with a **React + Vite** frontend and a **FastAPI (PyTorch CPU)** backend. **100% custom web application — zero Streamlit dependencies.**

---

## 🚀 Quick Start (`npm run dev`)

To launch the full application (both the FastAPI AI engine and the Vite web client) in one command:

```bash
npm run dev
```

The app will start concurrently:
- **Web App UI:** [http://localhost:5173](http://localhost:5173)
- **FastAPI Backend:** [http://localhost:8000](http://localhost:8000)
- **API Docs (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📁 Architecture Overview

```text
llm-pipeline/
├── package.json               # Node configuration, scripts, and dependencies
├── vite.config.js             # Vite config with API reverse proxy
├── index.html                 # Modern HTML5 shell with Plotly 3D engine
├── requirements.txt           # Python backend dependencies (FastAPI, PyTorch, etc.)
├── backend/
│   ├── main.py                # FastAPI REST endpoints covering all 8 stages
│   ├── config.py              # Models, presets, and color palettes
│   └── model_loader.py        # In-memory cached PyTorch/HF model loaders
├── utils/
│   ├── bpe_toy.py             # Pure Python educational BPE merge engine
│   ├── reduction.py           # PCA, t-SNE, UMAP 3D dimension reduction
│   └── retrieval_engine.py    # Modular VectorStore (cosine similarity / FAISS pluggable)
└── src/
    ├── App.jsx                # Main React dashboard & stage coordinator
    ├── main.jsx               # React entry point
    ├── index.css              # Dark theme styling, glassmorphism, typography
    ├── api/
    │   └── client.js          # REST client communicating with FastAPI
    └── components/
        ├── Navbar.jsx         # App header with model switcher (distilgpt2 vs gpt2)
        ├── Sidebar.jsx        # Stage navigation sidebar (Stages 1 through 8)
        ├── Plotly3D.jsx       # Interactive 3D WebGL renderer
        ├── VivaNotes.jsx      # Reusable expandable teaching & viva guide
        ├── Stage1Tokenizer.jsx# Stage 1: Tokenizer & BPE Engine
        ├── Stage2Embeddings.jsx# Stage 2: Embeddings & Vector Space
        ├── Stage3Semantic3D.jsx# Stage 3: 3D Semantic Space & Analogies
        ├── Stage4Positional.jsx# Stage 4: Positional Encoding 3D Wave
        ├── Stage5Attention.jsx# Stage 5: Multi-Head Attention in 3D
        ├── Stage6NextToken.jsx# Stage 6: Next-Token Sampling Sliders
        ├── Stage7Retrieval.jsx# Stage 7: Semantic Retrieval & 3D RAG Space
        └── Stage8Summary.jsx  # Stage 8: Pipeline Trace & Viva Cheat Sheet
```

---

## 🎓 Stage-by-Stage Feature Summary

### 1. Tokenizer & BPE Engine
- **Visual Badges:** Colored pill badges with Token IDs, character counts, and hexadecimal UTF-8 bytes. Visible indicators for leading spaces (`␣`).
- **Side-by-Side Comparison:** Compares GPT-2 BPE, Tiktoken `cl100k_base` (GPT-4), and BERT WordPiece.
- **Edge Cases:** Tests compound rare words, multi-byte family emojis (`👨‍👩‍👧‍👦`), and code indentation.
- **Interactive BPE Simulator:** Slider ($K=1 \dots 12$) showing how bottom-up frequency merges build a vocabulary from raw characters.

### 2. Embeddings & Vector Space
- **Token Embeddings ($W_E$):** Inspects raw weights from `wte` ($50,257 \times 768$).
- **Sentence Embeddings:** Extracts 384-dimensional pooled vectors via `sentence-transformers/all-MiniLM-L6-v2`.
- **Inspector Table & Heatmaps:** Displays vector magnitudes, first 10 dimensions, and live sentence similarity calculation.

### 3. 3D Semantic Space & Analogies
- **Rotatable 3D Scatter:** Reduces high-dimensional embeddings to 3D via PCA, t-SNE, or UMAP.
- **Preset Clusters:** Animals, Countries/Capitals, Verbs, Computer Tech, and Royalty.
- **3D Word Analogy Arithmetic:** Visualizes $\vec{v}_{\text{king}} - \vec{v}_{\text{man}} + \vec{v}_{\text{woman}} \approx \vec{v}_{\text{queen}}$ with directional 3D vector arrows.

### 4. Positional Encoding
- **Permutation Invariance:** Demonstrates why self-attention needs position information.
- **Sinusoidal 3D Wave Surface:** Interactive 3D wave surface showing high vs low frequency oscillations.
- **Learned Embeddings ($W_{PE}$):** Extracts real learned weights from `wpe`.
- **Vector Addition:** Visualizes $E_{\text{final}} = E_{\text{token}} + E_{\text{pos}}$ disambiguating identical tokens at different positions.

### 5. Multi-Head Self-Attention in 3D
- **Live Weights:** Extracts attention weights from real model forward passes with `output_attentions=True`.
- **Layer & Head Selectors:** Explores all 72 heads (DistilGPT2) or 144 heads (GPT-2).
- **3D Attention Landscape:** Plotly 3D surface where X = Query, Y = Key, Z = Softmax Attention Weight.
- **Causal Masking:** Visualizes lower-triangular autoregressive masking.

### 6. Next-Token Prediction & Sampling
- **Logits to Softmax:** Explains the unembedding projection $W_U$.
- **Live Sliders:** Temperature ($T$), Top-K, and Top-P (Nucleus sampling) reshaping candidate probabilities live.
- **Interactive Step Generator:** Autoregressively generates one token at a time and tracks context window evolution.

### 7. Semantic Retrieval (RAG Foundation)
- **Knowledge Base:** Curated document chunks embedded with `all-MiniLM-L6-v2`.
- **Vector Store:** Modular pure NumPy / cosine similarity backend.
- **3D Retrieval Space:** Visualizes corpus documents, query point, and top-k retrieval vectors with similarity scores.

### 8. End-to-End Pipeline Summary & Viva Master Guide
- **Single-Sentence Trace:** Sends one input sentence across all stages simultaneously with visual milestone cards.
- **Master Viva Cheat Sheet:** Curated questions and model answers covering examiner traps (Why divide by $\sqrt{d_k}$?, Why BPE over WordPiece?, Why temperature before softmax?).

### 9. Interactive AI/ML Pipeline Quiz
- **Mastery Certification:** 10 rigorous MCQs testing tokenization, embeddings, positional encoding, attention math, temperature, and RAG.
- **Dynamic Scoring & Badges:** Gold, Silver, and Bronze certification badges based on pipeline knowledge.
