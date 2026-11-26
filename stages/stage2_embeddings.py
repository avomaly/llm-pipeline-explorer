"""
Stage 2: Embeddings & Vector Space Inspector
Extracts and inspects:
1. Token embeddings from the model's embedding matrix (wte in GPT-2 / DistilGPT2, d=768)
2. Sentence embeddings from sentence-transformers (all-MiniLM-L6-v2, d=384)
3. Raw dimension inspector (first 10 dims, norms, heatmaps)
4. Teacher's corner & viva notes on context-free vs contextual representations
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

from config import SAMPLE_TEXTS
from utils.model_loader import (
    get_gpt2_tokenizer,
    get_gpt2_model,
    get_sentence_transformer
)
from utils.text_utils import validate_input_text, format_token_display_string


def render_stage2(active_model_id: str):
    st.markdown("## 📐 Stage 2: Embeddings — Converting Discrete Tokens to Dense Vectors")
    st.markdown(
        """
        > **Core Concept:** Token IDs are discrete integers (e.g. 15496). Neural networks require 
        > continuous vector spaces where geometry captures meaning. An **Embedding Layer** maps each integer 
        > to a high-dimensional continuous vector via a learned matrix lookup:
        > $$\\vec{x}_t = W_E[\\text{Token ID}] \\in \\mathbb{R}^{D}$$
        """
    )

    # ---------------------------------------------------------
    # 1. Text Input
    # ---------------------------------------------------------
    col_input, col_preset = st.columns([3, 2])
    with col_preset:
        preset_choice = st.selectbox(
            "Quick Presets:",
            options=list(SAMPLE_TEXTS.keys()),
            index=0,
            key="stage2_preset"
        )
    with col_input:
        text_input = st.text_area(
            "Input Text to Embed:",
            value=SAMPLE_TEXTS[preset_choice],
            height=85,
            key="stage2_input"
        )

    val_res = validate_input_text(text_input, max_chars=500)
    if val_res.message and not val_res.text:
        st.info(val_res.message)
        return
    elif val_res.is_truncated:
        st.warning(val_res.message)

    clean_text = val_res.text

    # Load Model and Tokenizer
    tokenizer = get_gpt2_tokenizer(active_model_id)
    model = get_gpt2_model(active_model_id)

    # Tokenize input
    tokens_pt = tokenizer(clean_text, return_tensors="pt")
    input_ids = tokens_pt["input_ids"][0]
    token_list = [format_token_display_string(tokenizer.decode([tid])) for tid in input_ids]

    # Extract word token embedding matrix: wte
    # In GPT-2: model.transformer.wte.weight of shape [vocab_size, hidden_dim]
    wte_matrix = model.transformer.wte.weight.detach().cpu()
    vocab_size, d_model = wte_matrix.shape

    # Extract token embedding vectors for the sequence
    with torch.no_grad():
        token_vectors = wte_matrix[input_ids].numpy()  # shape: (seq_len, d_model)

    # ---------------------------------------------------------
    # 2. Token Embedding Matrix (GPT-2 / DistilGPT2)
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader(f"1. Model Embedding Matrix (`wte` in `{active_model_id}`)")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Vocabulary Size (|V|)", f"{vocab_size:,}")
    with m2:
        st.metric("Embedding Dimension (D)", d_model)
    with m3:
        st.metric("Sequence Length (N)", len(token_list))
    with m4:
        total_params = vocab_size * d_model
        st.metric("Matrix Parameters", f"{total_params / 1e6:.1f} M")

    st.caption(
        f"The embedding matrix $W_E$ is a table of shape **({vocab_size:,} × {d_model})**. "
        "Looking up a token ID is a simple row index slice — mathematically equivalent to multiplying "
        "a one-hot vector $e_i$ by $W_E$."
    )

    # Inspector Table: First 10 dimensions of each token vector
    table_rows = []
    for idx, (tok_str, tid, vec) in enumerate(zip(token_list, input_ids.tolist(), token_vectors)):
        norm = float(np.linalg.norm(vec))
        row = {
            "Position": idx,
            "Token": tok_str,
            "Token ID": tid,
            "L2 Norm (||v||)": round(norm, 3)
        }
        for d in range(10):
            row[f"Dim {d}"] = round(float(vec[d]), 4)
        table_rows.append(row)

    st.markdown("**Token Vectors (First 10 Dimensions & L2 Norms):**")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # Heatmap of First 40 Dimensions across tokens
    st.markdown("**Embedding Values Heatmap (Tokens × First 40 Dimensions):**")
    fig_heat = px.imshow(
        token_vectors[:, :40],
        x=[f"Dim {i}" for i in range(40)],
        y=token_list,
        color_continuous_scale="Viridis",
        aspect="auto",
        labels=dict(x="Embedding Dimension", y="Token", color="Value")
    )
    fig_heat.update_layout(height=350, margin=dict(l=0, r=0, t=20, b=0))
    st.plotly_chart(fig_heat, use_container_width=True)

    # ---------------------------------------------------------
    # 3. Sentence Embeddings (all-MiniLM-L6-v2)
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("2. Sentence Embeddings (`sentence-transformers/all-MiniLM-L6-v2`)")
    st.markdown(
        """
        While GPT-2 embeddings represent individual subword tokens, **Sentence Transformers** 
        pool token representations across the full sentence to produce a single dense vector 
        capturing the sentence's overall semantic meaning.
        """
    )

    sentence_model = get_sentence_transformer()
    sent_vec = sentence_model.encode(clean_text)  # shape (384,)

    sm_col1, sm_col2, sm_col3, sm_col4 = st.columns(4)
    with sm_col1:
        st.metric("Sentence Dim (D)", len(sent_vec))
    with sm_col2:
        st.metric("L2 Norm", f"{float(np.linalg.norm(sent_vec)):.3f}")
    with sm_col3:
        st.metric("Vector Mean", f"{float(np.mean(sent_vec)):.4f}")
    with sm_col4:
        st.metric("Std Dev", f"{float(np.std(sent_vec)):.4f}")

    # Sentence Vector First 20 Dimensions Bar Chart
    first_20_dims = pd.DataFrame({
        "Dimension": [f"Dim {i}" for i in range(20)],
        "Value": sent_vec[:20]
    })
    fig_bar = px.bar(
        first_20_dims,
        x="Dimension",
        y="Value",
        color="Value",
        color_continuous_scale="Tealgrn",
        title="First 20 Dimensions of Sentence Vector"
    )
    fig_bar.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_bar, use_container_width=True)

    # Live Sentence Similarity Comparison Lab
    st.markdown("**🔬 Sentence Cosine Similarity Lab:**")
    comp_col_a, comp_col_b = st.columns(2)
    with comp_col_a:
        sent_a = st.text_input("Sentence A:", value="The puppy ran across the green park.")
    with comp_col_b:
        sent_b = st.text_input("Sentence B:", value="A young dog was sprinting on the grass.")

    if sent_a and sent_b:
        emb_a = sentence_model.encode(sent_a)
        emb_b = sentence_model.encode(sent_b)
        cosine_sim = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))

        st.metric("Cosine Similarity:", f"{cosine_sim:.4f}  (Range: -1.0 to +1.0)")
        if cosine_sim > 0.75:
            st.success("High Semantic Similarity: Both sentences express closely related thoughts!")
        elif cosine_sim > 0.4:
            st.info("Moderate Semantic Similarity: Sentences share general context.")
        else:
            st.warning("Low Semantic Similarity: Sentences have distinct meanings.")

    # ---------------------------------------------------------
    # 4. Teaching Layer & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Token Embeddings vs Sentence Embeddings (Viva Notes)"):
        st.markdown(
            """
            ### 1. What is an Embedding Matrix Mathematically?
            - In PyTorch, an `nn.Embedding(V, D)` layer is simply a weight matrix $W_E \\in \\mathbb{R}^{V \\times D}$.
            - If token ID is $k$, the embedding is the $k$-th row of $W_E$:
              $$\\vec{x} = e_k^T W_E = W_E[k, :]$$
            - During training via Backpropagation, each row $W_E[k]$ is updated using stochastic gradient descent (SGD / AdamW). Words that appear in similar linguistic contexts are pushed closer together in dot product space (Distributional Hypothesis: Harris, 1954).

            ---

            ### 2. Context-Free vs Contextual Embeddings
            - **Token Embeddings ($W_E$):** Are **context-free**. The token `'apple'` receives the exact same initial vector whether the sentence is *"I ate an apple"* or *"Apple released the iPhone"*.
            - **Contextual Embeddings (Transformer output):** Once token vectors pass through Self-Attention layers, each token's representation is dynamically updated by incorporating information from neighboring tokens.
            - **Sentence Embeddings:** Pooled output (e.g. Mean Pooling) over all contextual tokens, specifically fine-tuned with contrastive loss to measure semantic equivalence.

            ---

            ### 3. Viva & Interview Questions
            - **Q: Why are embedding dimensions typically powers of 2 (e.g. 768, 1024, 4096)?**  
              *A:* GPU tensor cores and SIMD CPU vector units (AVX-512 / ARM NEON) operate most efficiently on memory alignments that are multiples of 32 or 64.
            - **Q: What is the purpose of L2-normalizing embeddings?**  
              *A:* When vectors are normalized to unit length ($\\|v\\|_2 = 1$), Cosine Similarity simplifies directly to the Euclidean Dot Product: $\\cos(u, v) = u \\cdot v$, which can be computed with high-speed BLAS matrix multiplication.
            - **Q: What fraction of an LLM's parameters reside in the embedding matrix?**  
              *A:* In small models like GPT-2, $W_E$ takes $50,257 \\times 768 \\approx 38.6\\text{M}$ parameters — nearly **30% to 40%** of the entire model parameter budget!
            """
        )
