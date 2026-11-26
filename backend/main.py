"""
FastAPI Backend Entrypoint for LLM Pipeline Explorer
Exposes endpoints for all 8 stages of the LLM architecture:
1. Tokenizer & BPE Engine
2. Embeddings & Vector Space
3. 3D Semantic Space & Analogies
4. Positional Encoding & 3D Wave Surface
5. Multi-Head Self-Attention in 3D
6. Next-Token Sampling & Autoregressive Generation
7. Semantic Retrieval & 3D RAG Space
8. End-to-End Pipeline Summary
"""

import sys
from pathlib import Path

# Ensure workspace root is always on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F

from backend.config import (
    DEFAULT_MODEL_ID,
    AVAILABLE_MODELS,
    SAMPLE_TEXTS,
    BPE_TOY_PRESETS,
    PRESET_CLUSTERS,
    DEFAULT_DOCUMENTS,
    TOKEN_PALETTE
)
from backend.model_loader import (
    get_gpt2_tokenizer,
    get_gpt2_model,
    get_bert_tokenizer,
    get_tiktoken_encoder,
    get_sentence_transformer
)
from utils.bpe_toy import run_toy_bpe, segment_word_with_bpe
from utils.reduction import reduce_to_3d
from utils.retrieval_engine import VectorStore

app = FastAPI(title="LLM Pipeline Explorer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def format_token_str(s: str) -> str:
    if s.startswith("Ġ"):
        return f"␣{s[1:]}"
    elif s.startswith(" "):
        return f"␣{s[1:]}"
    elif s == "\n":
        return "\\n"
    elif s == "\t":
        return "\\t"
    return s

def get_bytes_hex(s: str) -> str:
    clean = s[1:] if s.startswith("Ġ") else s
    try:
        return " ".join([f"0x{b:02X}" for b in clean.encode("utf-8")])
    except Exception:
        return "N/A"


# -----------------------------------------------------------------------------
# Config & Presets
# -----------------------------------------------------------------------------
@app.get("/api/health")
def healthcheck():
    return {"status": "ok", "service": "LLM Pipeline Explorer"}


@app.get("/api/config")
def get_config():
    return {
        "available_models": AVAILABLE_MODELS,
        "sample_texts": SAMPLE_TEXTS,
        "bpe_presets": list(BPE_TOY_PRESETS.keys()),
        "preset_clusters": PRESET_CLUSTERS,
        "default_documents": DEFAULT_DOCUMENTS,
        "token_palette": TOKEN_PALETTE
    }


@app.get("/api/model-info")
def get_model_info(model_id: str = DEFAULT_MODEL_ID):
    try:
        model = get_gpt2_model(model_id)
        tok = get_gpt2_tokenizer(model_id)
        param_count = sum(p.numel() for p in model.parameters())
        cfg = model.config
        return {
            "model_id": model_id,
            "architecture": type(model).__name__,
            "vocab_size": cfg.vocab_size,
            "embedding_dim": cfg.n_embd,
            "num_layers": cfg.n_layer,
            "num_heads": cfg.n_head,
            "head_dim": cfg.n_embd // cfg.n_head,
            "max_positions": cfg.n_positions,
            "parameter_count": param_count,
            "parameter_count_formatted": f"{param_count / 1e6:.1f}M",
            "device": "CPU"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------------------------------------------
# Stage 1: Tokenizer
# -----------------------------------------------------------------------------
class TokenizeRequest(BaseModel):
    text: str
    model_id: str = DEFAULT_MODEL_ID

@app.post("/api/tokenize")
def tokenize_text(req: TokenizeRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    gpt2_tok = get_gpt2_tokenizer(req.model_id)
    bert_tok = get_bert_tokenizer()
    tik_enc = get_tiktoken_encoder()

    # Active GPT-2 Tokenization
    gpt2_ids = gpt2_tok.encode(text, add_special_tokens=False)
    gpt2_raw = [gpt2_tok.decode([tid]) for tid in gpt2_ids]
    gpt2_hf = gpt2_tok.convert_ids_to_tokens(gpt2_ids)

    tokens_data = []
    for idx, (tid, hf_t, raw_t) in enumerate(zip(gpt2_ids, gpt2_hf, gpt2_raw)):
        color = TOKEN_PALETTE[idx % len(TOKEN_PALETTE)]
        tokens_data.append({
            "index": idx,
            "token_id": tid,
            "token_str": format_token_str(hf_t),
            "raw_str": raw_t,
            "bytes_hex": get_bytes_hex(hf_t),
            "length": len(raw_t),
            "color": color
        })

    # Comparisons
    tik_ids = tik_enc.encode(text)
    tik_tokens = [repr(tik_enc.decode([tid])) for tid in tik_ids]

    bert_ids = bert_tok.encode(text, add_special_tokens=False)
    bert_tokens = [format_token_str(t) for t in bert_tok.convert_ids_to_tokens(bert_ids)]

    return {
        "text": text,
        "char_count": len(text),
        "gpt2": {
            "token_count": len(gpt2_ids),
            "chars_per_token": round(len(text) / max(len(gpt2_ids), 1), 2),
            "vocab_size": gpt2_tok.vocab_size,
            "tokens": tokens_data
        },
        "tiktoken": {
            "token_count": len(tik_ids),
            "chars_per_token": round(len(text) / max(len(tik_ids), 1), 2),
            "vocab_size": 100277,
            "tokens": tik_tokens
        },
        "bert": {
            "token_count": len(bert_ids),
            "chars_per_token": round(len(text) / max(len(bert_ids), 1), 2),
            "vocab_size": bert_tok.vocab_size,
            "tokens": bert_tokens
        }
    }


class BpeRequest(BaseModel):
    preset: str
    num_merges: int = 6
    test_word: Optional[str] = "lowest"

@app.post("/api/bpe-merge")
def bpe_merge(req: BpeRequest):
    corpus = BPE_TOY_PRESETS.get(req.preset, BPE_TOY_PRESETS["Morphology (low / new / wide)"])
    result = run_toy_bpe(corpus, num_merges=req.num_merges)
    segmented = []
    if req.test_word:
        segmented = segment_word_with_bpe(req.test_word, result["learned_merges"])
    return {
        "initial_alphabet": result["initial_alphabet"],
        "learned_merges": result["learned_merges"],
        "final_vocabulary": result["final_vocabulary"],
        "segmented_test_word": segmented
    }


# -----------------------------------------------------------------------------
# Stage 2: Embeddings
# -----------------------------------------------------------------------------
class EmbeddingRequest(BaseModel):
    text: str
    model_id: str = DEFAULT_MODEL_ID
    compare_sentence: Optional[str] = None

@app.post("/api/embeddings")
def get_embeddings(req: EmbeddingRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)
    sent_model = get_sentence_transformer()

    # Token embeddings from wte
    input_ids = tok.encode(text, return_tensors="pt")[0]
    token_strs = [format_token_str(tok.decode([tid])) for tid in input_ids]

    wte = model.transformer.wte.weight.detach().cpu()
    with torch.no_grad():
        token_vecs = wte[input_ids].numpy()

    token_inspector = []
    for idx, (tid, s, v) in enumerate(zip(input_ids.tolist(), token_strs, token_vecs)):
        token_inspector.append({
            "position": idx,
            "token": s,
            "token_id": tid,
            "norm": round(float(np.linalg.norm(v)), 3),
            "first_10_dims": [round(float(x), 4) for x in v[:10]]
        })

    # Sentence Embedding
    sent_vec = sent_model.encode(text)
    comp_score = None
    if req.compare_sentence and req.compare_sentence.strip():
        comp_vec = sent_model.encode(req.compare_sentence.strip())
        comp_score = float(np.dot(sent_vec, comp_vec) / (np.linalg.norm(sent_vec) * np.linalg.norm(comp_vec)))

    return {
        "vocab_size": int(wte.shape[0]),
        "hidden_dim": int(wte.shape[1]),
        "token_inspector": token_inspector,
        "heatmap_slice": {
            "tokens": token_strs,
            "matrix": token_vecs[:, :30].tolist(),
            "dims": [f"Dim {i}" for i in range(30)]
        },
        "sentence_embedding": {
            "dim": len(sent_vec),
            "norm": round(float(np.linalg.norm(sent_vec)), 3),
            "mean": round(float(np.mean(sent_vec)), 4),
            "std": round(float(np.std(sent_vec)), 4),
            "first_20_dims": [round(float(x), 4) for x in sent_vec[:20]],
            "compare_score": round(comp_score, 4) if comp_score is not None else None
        }
    }


# -----------------------------------------------------------------------------
# Stage 3: 3D Semantic Space & Analogies
# -----------------------------------------------------------------------------
class Semantic3DRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    categories: List[str]
    custom_words: Optional[str] = ""
    method: str = "PCA"
    perplexity: int = 7
    n_neighbors: int = 5
    analogy_a: str = "king"
    analogy_b: str = "man"
    analogy_c: str = "woman"

def get_word_vec(word: str, tok, wte):
    tids = tok.encode(f" {word.strip()}", add_special_tokens=False)
    if not tids:
        tids = tok.encode(word.strip(), add_special_tokens=False)
    with torch.no_grad():
        v = wte[tids].numpy()
        return np.mean(v, axis=0)

@app.post("/api/embeddings-3d")
def get_embeddings_3d(req: Semantic3DRequest):
    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)
    wte = model.transformer.wte.weight.detach().cpu()

    words = []
    cats = []
    for c in req.categories:
        for w in PRESET_CLUSTERS.get(c, []):
            words.append(w)
            cats.append(c)

    if req.custom_words:
        for w in req.custom_words.split(","):
            cw = w.strip().lower()
            if cw and cw not in words:
                words.append(cw)
                cats.append("Custom Words")

    if len(words) < 3:
        raise HTTPException(status_code=400, detail="Select at least 3 words.")

    vectors = np.array([get_word_vec(w, tok, wte) for w in words])
    coords_3d = reduce_to_3d(vectors, method=req.method, perplexity=req.perplexity, n_neighbors=req.n_neighbors)

    points = []
    for i, (w, c, (x, y, z)) in enumerate(zip(words, cats, coords_3d)):
        points.append({
            "word": w,
            "category": c,
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "z": round(float(z), 3)
        })

    # Analogy calculation: A - B + C
    wa, wb, wc = req.analogy_a.strip().lower(), req.analogy_b.strip().lower(), req.analogy_c.strip().lower()
    analogy_pool = list(dict.fromkeys([wa, wb, wc, "queen", "princess", "prince", "monarch", "girl", "boy"]))
    an_vecs = {w: get_word_vec(w, tok, wte) for w in analogy_pool}
    target_vec = an_vecs[wa] - an_vecs[wb] + an_vecs[wc]

    analogy_ranking = []
    for w, v in an_vecs.items():
        if w in [wa, wb, wc]:
            continue
        sim = float(np.dot(target_vec, v) / (np.linalg.norm(target_vec) * np.linalg.norm(v)))
        analogy_ranking.append({"word": w, "score": round(sim, 4)})
    analogy_ranking.sort(key=lambda x: x["score"], reverse=True)

    an_coords = reduce_to_3d(np.array([an_vecs[w] for w in analogy_pool]), method="PCA")
    analogy_points = {w: [round(float(c), 3) for c in an_coords[i]] for i, w in enumerate(analogy_pool)}

    return {
        "points": points,
        "analogy": {
            "ranking": analogy_ranking,
            "points": analogy_points,
            "pairs": [[wb, wa], [wc, analogy_ranking[0]["word"] if analogy_ranking else "queen"]]
        }
    }


# -----------------------------------------------------------------------------
# Stage 4: Positional Encoding
# -----------------------------------------------------------------------------
class PositionalRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    seq_len: int = 36
    d_model: int = 48
    sample_text: str = "The dog saw another dog running in the park."
    pos1: int = 1
    pos2: int = 4

@app.post("/api/positional")
def get_positional(req: PositionalRequest):
    seq_len, d_model = req.seq_len, req.d_model
    pe = np.zeros((seq_len, d_model))
    pos = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div_term)
    pe[:, 1::2] = np.cos(pos * div_term)

    # Learned PE from GPT-2
    model = get_gpt2_model(req.model_id)
    tok = get_gpt2_tokenizer(req.model_id)
    wpe = model.transformer.wpe.weight.detach().cpu().numpy()

    # Vector Addition Demo
    inputs = tok(req.sample_text, return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    token_strs = [format_token_str(tok.decode([tid])) for tid in input_ids]

    with torch.no_grad():
        wte_v = model.transformer.wte(input_ids).cpu().numpy()
        positions = torch.arange(len(input_ids))
        wpe_v = model.transformer.wpe(positions).cpu().numpy()
        comb_v = wte_v + wpe_v

    p1 = min(req.pos1, len(token_strs) - 1)
    p2 = min(req.pos2, len(token_strs) - 1)

    v_tok1, v_tok2 = wte_v[p1], wte_v[p2]
    v_cb1, v_cb2 = comb_v[p1], comb_v[p2]

    cos_tok = float(np.dot(v_tok1, v_tok2) / (np.linalg.norm(v_tok1) * np.linalg.norm(v_tok2)))
    cos_cb = float(np.dot(v_cb1, v_cb2) / (np.linalg.norm(v_cb1) * np.linalg.norm(v_cb2)))

    return {
        "sinusoidal_surface": {
            "z": pe.tolist(),
            "seq_len": seq_len,
            "d_model": d_model
        },
        "learned_slice": {
            "matrix": wpe[:30, :30].tolist(),
            "max_positions": int(wpe.shape[0]),
            "hidden_dim": int(wpe.shape[1])
        },
        "vector_addition": {
            "tokens": token_strs,
            "pos1": p1,
            "pos2": p2,
            "token1": token_strs[p1],
            "token2": token_strs[p2],
            "raw_cosine": round(cos_tok, 4),
            "combined_cosine": round(cos_cb, 4)
        }
    }


# -----------------------------------------------------------------------------
# Stage 5: Attention
# -----------------------------------------------------------------------------
class AttentionRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    text: str = "The animal didn't cross the street because it was too tired."
    layer: int = 5
    head: int = 2

@app.post("/api/attention")
def get_attention(req: AttentionRequest):
    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)

    inputs = tok(req.text, return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    token_strs = [format_token_str(tok.decode([tid])) for tid in input_ids]

    with torch.no_grad():
        out = model(**inputs, output_attentions=True)
        attentions = out.attentions  # tuple of (batch, heads, seq, seq)

    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]
    l = min(req.layer, n_layers - 1)
    h = min(req.head, n_heads - 1)

    attn_matrix = attentions[l][0, h].cpu().numpy()

    return {
        "tokens": token_strs,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "layer": l,
        "head": h,
        "matrix": attn_matrix.tolist()
    }


# -----------------------------------------------------------------------------
# Stage 6: Next-Token Prediction
# -----------------------------------------------------------------------------
class NextTokenRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    prompt: str = "The capital of France is"
    temperature: float = 0.7
    top_k: int = 10
    top_p: float = 0.9

@app.post("/api/next-token")
def next_token(req: NextTokenRequest):
    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)

    inputs = tok(req.prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[0, -1, :].clone()

    scaled = logits / max(req.temperature, 1e-4)

    if req.top_k > 0:
        val, _ = torch.topk(scaled, min(req.top_k, scaled.size(-1)))
        scaled[scaled < val[-1]] = -float("Inf")

    if req.top_p < 1.0:
        sorted_l, sorted_idx = torch.sort(scaled, descending=True)
        cum_p = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
        remove = cum_p > req.top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = 0
        scaled[sorted_idx[remove]] = -float("Inf")

    probs = F.softmax(scaled, dim=-1).cpu().numpy()
    top_idx = np.argsort(probs)[::-1][:10]

    candidates = []
    for idx in top_idx:
        p = float(probs[idx])
        if p > 0:
            candidates.append({
                "token": format_token_str(tok.decode([int(idx)])),
                "token_id": int(idx),
                "probability": round(p, 4),
                "percentage": f"{p * 100:.2f}%"
            })

    return {"candidates": candidates}


class StepGenRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    context: str
    temperature: float = 0.7

@app.post("/api/generate-step")
def generate_step(req: StepGenRequest):
    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)

    inputs = tok(req.context, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[0, -1, :]

    scaled = logits / max(req.temperature, 1e-4)
    probs = F.softmax(scaled, dim=-1)
    next_id = int(torch.multinomial(probs, num_samples=1).item())
    next_str = tok.decode([next_id])
    next_prob = float(probs[next_id].item())

    return {
        "next_token": format_token_str(next_str),
        "raw_token": next_str,
        "token_id": next_id,
        "probability": round(next_prob, 4),
        "updated_context": req.context + next_str
    }


# -----------------------------------------------------------------------------
# Stage 7: Semantic Retrieval (RAG)
# -----------------------------------------------------------------------------
class RetrievalRequest(BaseModel):
    documents: List[str]
    query: str
    top_k: int = 3

@app.post("/api/retrieval")
def retrieval_demo(req: RetrievalRequest):
    docs = [d.strip() for d in req.documents if d.strip()]
    if len(docs) < 2:
        raise HTTPException(status_code=400, detail="Provide at least 2 documents")

    sent_model = get_sentence_transformer()
    doc_embs = sent_model.encode(docs)

    store = VectorStore()
    store.add_documents(docs, doc_embs)

    q_vec = sent_model.encode([req.query.strip()])[0]
    results = store.search(q_vec, top_k=req.top_k)

    # 3D projection of docs + query
    all_v = np.vstack([doc_embs, q_vec.reshape(1, -1)])
    coords = reduce_to_3d(all_v, method="PCA")
    doc_coords = coords[:-1]
    query_coord = coords[-1]

    doc_points = []
    for idx, (txt, (x, y, z)) in enumerate(zip(docs, doc_coords)):
        is_top = any(r["index"] == idx for r in results)
        doc_points.append({
            "index": idx,
            "text": txt,
            "is_retrieved": is_top,
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "z": round(float(z), 3)
        })

    return {
        "results": results,
        "query_coord": [round(float(c), 3) for c in query_coord],
        "doc_points": doc_points
    }


# -----------------------------------------------------------------------------
# Stage 8: Pipeline Trace
# -----------------------------------------------------------------------------
class TraceRequest(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    sentence: str

@app.post("/api/pipeline-trace")
def pipeline_trace(req: TraceRequest):
    tok = get_gpt2_tokenizer(req.model_id)
    model = get_gpt2_model(req.model_id)

    text = req.sentence.strip()
    inputs = tok(text, return_tensors="pt")
    input_ids = inputs["input_ids"][0]
    token_strs = [format_token_str(tok.decode([tid])) for tid in input_ids]

    with torch.no_grad():
        wte = model.transformer.wte(input_ids).cpu().numpy()
        pos = torch.arange(len(input_ids))
        wpe = model.transformer.wpe(pos).cpu().numpy()
        comb = wte + wpe
        outputs = model(**inputs, output_attentions=True)
        last_logits = outputs.logits[0, -1, :]
        top_probs, top_ids = torch.topk(F.softmax(last_logits, dim=-1), 5)

    preds = []
    for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
        preds.append({
            "token": format_token_str(tok.decode([tid])),
            "token_id": tid,
            "percentage": f"{p * 100:.2f}%"
        })

    return {
        "char_count": len(text),
        "token_count": len(input_ids),
        "tokens": token_strs,
        "token_ids": input_ids.tolist(),
        "vector_dim": int(wte.shape[1]),
        "first_token_preview": [round(float(v), 3) for v in wte[0, :6]],
        "num_layers": len(outputs.attentions),
        "num_heads": outputs.attentions[0].shape[1],
        "top_predictions": preds
    }


# Mount built frontend static files if dist/ directory exists
DIST_DIR = ROOT_DIR / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Starting LLM Pipeline Explorer on http://localhost:8000\n")
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
