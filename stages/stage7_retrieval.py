"""
Stage 7: Semantic Retrieval Demo (RAG Vector Space in 3D)
Demonstrates the foundation of Retrieval-Augmented Generation (RAG):
- Chunks and embeds documents using sentence-transformers (all-MiniLM-L6-v2)
- Stores vectors in a modular VectorStore (NumPy / Cosine similarity)
- Embeds user search query into the shared vector space
- Interactive 3D visualization showing query point, corpus chunks, and retrieval vectors
- Viva notes on RAG, chunking, and bi-encoders vs cross-encoders
"""

import streamlit as st
import numpy as np
import pandas as pd

from utils.model_loader import get_sentence_transformer
from utils.retrieval_engine import VectorStore
from utils.reduction import reduce_to_3d
from utils.plotting_3d import plot_retrieval_3d
from utils.text_utils import validate_input_text


DEFAULT_DOCUMENTS = [
    "Transformers utilize self-attention mechanisms to process tokens in parallel across sequence positions.",
    "Byte-Pair Encoding (BPE) merges the most frequent adjacent character pairs to build subword vocabularies.",
    "Positional encodings inject sequential order into the permutation-invariant self-attention layers.",
    "Embedding matrices map discrete token integer IDs into continuous high-dimensional vector representations.",
    "Autoregressive next-token prediction samples words from vocabulary logits using temperature scaling.",
    "Convolutional neural networks apply sliding spatial filters over grid structures for computer vision tasks.",
    "Recurrent neural networks maintain hidden states that are sequentially updated across time steps.",
    "Vector databases index dense embeddings using hierarchical graphs or inverted file indexes for fast search.",
    "Large language models undergo pre-training on web corpora followed by instruction fine-tuning and RLHF.",
    "Backpropagation computes partial derivatives of the loss with respect to weights using the chain rule."
]


def render_stage7():
    st.markdown("## 🔍 Stage 7: Semantic Retrieval Demo — RAG Foundation in 3D")
    st.markdown(
        """
        > **Core Concept:** LLMs cannot memorize all world data inside static weights. 
        > In **Retrieval-Augmented Generation (RAG)**, external documents are converted into dense embeddings 
        > and stored in a vector index. When a user asks a query, the query is embedded into the **exact same vector space**, 
        > and nearest neighbors are fetched via cosine similarity!
        """
    )

    sentence_model = get_sentence_transformer()

    # ---------------------------------------------------------
    # 1. Corpus Management
    # ---------------------------------------------------------
    st.subheader("1. Document Collection (Knowledge Base)")

    with st.expander("📝 View / Edit Document Chunks in Knowledge Base", expanded=False):
        docs_text = st.text_area(
            "Corpus Documents (one chunk per line):",
            value="\n".join(DEFAULT_DOCUMENTS),
            height=180
        )

    doc_chunks = [line.strip() for line in docs_text.split("\n") if line.strip()]
    if len(doc_chunks) < 3:
        st.warning("Please provide at least 3 document chunks.")
        return

    # Embed documents
    with st.spinner("Embedding document collection..."):
        doc_embeddings = sentence_model.encode(doc_chunks)

    # Initialize Vector Store
    vector_store = VectorStore()
    vector_store.add_documents(doc_chunks, doc_embeddings)

    st.success(f"Indexed {len(doc_chunks)} chunks into vector store (Embedding dimension: {doc_embeddings.shape[1]}).")

    # ---------------------------------------------------------
    # 2. Query Search
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("2. Semantic Query Search")

    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        query = st.text_input(
            "Search Query:",
            value="How does a transformer know the position of words in a sentence?"
        )
    with q_col2:
        top_k = st.slider("Top-K Retrieved:", min_value=1, max_value=min(5, len(doc_chunks)), value=3)

    val = validate_input_text(query)
    if not val.text:
        st.info("Please enter a query.")
        return

    # Embed Query
    query_vector = sentence_model.encode([val.text])[0]

    # Search Vector Store
    search_results = vector_store.search(query_vector, top_k=top_k)

    # ---------------------------------------------------------
    # 3. 3D Retrieval Space Visualizer
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("3. 3D Vector Retrieval Space")
    st.caption(
        "Both the corpus documents and user query are projected into 3D. "
        "Emerald green nodes indicate Top-K retrieved chunks with similarity links."
    )

    # Combine all vectors to project to 3D together
    all_vectors = np.vstack([doc_embeddings, query_vector.reshape(1, -1)])
    all_coords_3d = reduce_to_3d(all_vectors, method="PCA", random_state=42)

    doc_coords_3d = all_coords_3d[:-1]
    query_coord_3d = all_coords_3d[-1]

    top_indices = [res["index"] for res in search_results]
    top_scores = [res["score"] for res in search_results]

    fig_rag_3d = plot_retrieval_3d(
        doc_coords=doc_coords_3d,
        doc_texts=doc_chunks,
        query_coord=query_coord_3d,
        query_text=val.text,
        top_k_indices=top_indices,
        similarity_scores=top_scores
    )
    st.plotly_chart(fig_rag_3d, use_container_width=True)

    # ---------------------------------------------------------
    # 4. Retrieved Chunks Card Display
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("4. Top Retrieved Results")

    for rank, res in enumerate(search_results):
        score = res["score"]
        color_bar = "#10B981" if score > 0.6 else "#F59E0B"
        st.markdown(
            f"""
            <div style="
                border-left: 5px solid {color_bar};
                background: #F8FAFC;
                padding: 12px 16px;
                border-radius: 8px;
                margin-bottom: 10px;
                border: 1px solid #E2E8F0;
            ">
                <span style="font-weight: 700; color: #0F172A;">Rank #{rank + 1}</span> &nbsp;|&nbsp; 
                <span style="color: #64748B;">Cosine Similarity: <b>{score:.4f}</b></span>
                <p style="margin: 6px 0 0 0; font-size: 14px; color: #334155;">{res['text']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ---------------------------------------------------------
    # Teacher's Corner & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Semantic Retrieval & Vector Search (Viva Notes)"):
        st.markdown(
            """
            ### 1. How Semantic Retrieval Works in RAG
            1. **Offline Phase (Indexing):** Large documents are split into manageable chunks (e.g. 256-512 tokens). A Bi-Encoder (such as `all-MiniLM-L6-v2`) computes dense embeddings, stored in a Vector DB index (NumPy, FAISS, Milvus, Chroma).
            2. **Online Phase (Querying):** When the user asks a question, the query is passed through the same Bi-Encoder to generate $\\vec{q}$.
            3. **Similarity Search:** Inner product / cosine similarity is calculated:
               $$\\text{score}(q, d) = \\frac{\\vec{q} \\cdot \\vec{d}}{\\|\\vec{q}\\| \\|\\vec{d}\\|}$$
            4. **Context Injection:** Top-K retrieved chunks are formatted into the LLM system prompt: *"Answer the question using only the provided context below..."*

            ---

            ### 2. Bi-Encoder vs Cross-Encoder
            - **Bi-Encoder (Used here):** Embeds documents and queries independently into fixed-size vectors ($O(1)$ search after indexing). Extremely fast, but lacks deep cross-attention between question words and document words.
            - **Cross-Encoder (Re-ranker):** Concatenates `[CLS] Query [SEP] Document [SEP]` and processes them together through all transformer attention layers. Very accurate, but computationally expensive ($O(N)$ transformer forward passes per query). Best practice: Retrieve top-50 with Bi-Encoder, re-rank top-5 with Cross-Encoder.

            ---

            ### 3. Swapping in `faiss-cpu`
            In our modular `utils/retrieval_engine.py`, search is cleanly encapsulated. To swap in FAISS:
            ```python
            import faiss
            index = faiss.IndexFlatIP(dimension) # Exact Inner Product search
            index.add(normalized_embeddings.astype('float32'))
            distances, indices = index.search(query_vec.astype('float32'), top_k)
            ```
            """
        )
