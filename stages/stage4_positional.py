"""
Stage 4: Positional Encoding & 3D Wave Surfaces
Explores:
1. Permutation invariance of self-attention (why position encoding is required)
2. Sinusoidal Positional Encoding (Vaswani et al. 2017) with 2D Heatmap & 3D Surface Plot
3. Learned Positional Embeddings (wpe matrix in GPT-2 / DistilGPT2)
4. Vector Addition: E_final = E_token + E_pos
5. Viva notes (Absolute vs Relative vs RoPE)
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

from utils.model_loader import get_gpt2_tokenizer, get_gpt2_model
from utils.plotting_3d import plot_positional_encoding_3d
from utils.text_utils import format_token_display_string


def generate_sinusoidal_pe(seq_len: int, d_model: int) -> np.ndarray:
    """
    Computes standard sinusoidal positional encoding matrix (Vaswani et al. 2017).
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = np.zeros((seq_len, d_model))
    positions = np.arange(seq_len)[:, np.newaxis]  # shape (seq_len, 1)
    
    # Division term: 10000^(2i / d_model)
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    
    pe[:, 0::2] = np.sin(positions * div_term)
    pe[:, 1::2] = np.cos(positions * div_term)
    return pe


def render_stage4(active_model_id: str):
    st.markdown("## 〰️ Stage 4: Positional Encoding — Injecting Sequence Order")
    st.markdown(
        """
        > **Core Concept:** Unlike RNNs, Transformer Self-Attention processes all tokens **in parallel**! 
        > The attention formula $\\text{softmax}(QK^T / \\sqrt{d_k})V$ is completely **permutation invariant** — 
        > it cannot tell whether a token is at the beginning or the end. 
        > To provide order awareness, we inject a positional vector into every token embedding:
        > $$\\vec{x}_{\\text{final}} = \\vec{E}_{\\text{token}} + \\vec{E}_{\\text{pos}}$$
        """
    )

    tab_sinusoidal, tab_learned, tab_addition = st.tabs([
        "🌊 1. Sinusoidal 3D Wave Surface (Vaswani 2017)",
        "🧠 2. Learned Positional Matrix (GPT-2 `wpe`)",
        "➕ 3. Vector Addition Demo (Token + Position)"
    ])

    # =========================================================================
    # TAB 1: Sinusoidal Positional Encoding (3D Surface)
    # =========================================================================
    with tab_sinusoidal:
        st.subheader("1. Sinusoidal Positional Encoding (Vaswani et al. 2017)")
        st.markdown(
            """
            $$\\text{PE}_{(pos, 2i)} = \\sin\\left(\\frac{pos}{10000^{2i/d}}\\right), \\quad 
              \\text{PE}_{(pos, 2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/d}}\\right)$$
            Low dimensions oscillate rapidly with high frequencies; high dimensions oscillate slowly with long wavelengths.
            """
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            seq_len = st.slider("Sequence Length (pos):", min_value=10, max_value=128, value=48)
        with col_s2:
            d_model = st.slider("Embedding Dimension (d_model):", min_value=16, max_value=128, value=64, step=8)

        pe_matrix = generate_sinusoidal_pe(seq_len=seq_len, d_model=d_model)

        # 3D Surface Plot
        fig_pe_3d = plot_positional_encoding_3d(pe_matrix, max_len=seq_len, d_model=d_model)
        st.plotly_chart(fig_pe_3d, use_container_width=True)

        # 2D Heatmap
        with st.expander("🔍 View 2D Positional Encoding Heatmap"):
            fig_2d = px.imshow(
                pe_matrix,
                labels=dict(x="Embedding Dimension (i)", y="Token Position (pos)", color="Value"),
                color_continuous_scale="RdBu_r",
                zmin=-1.0,
                zmax=1.0,
                title="Sinusoidal PE Matrix: Position vs Dimension"
            )
            fig_2d.update_layout(height=380)
            st.plotly_chart(fig_2d, use_container_width=True)

    # =========================================================================
    # TAB 2: Learned Positional Embeddings (GPT-2 wpe)
    # =========================================================================
    with tab_learned:
        st.subheader(f"2. Learned Positional Matrix (`wpe` in `{active_model_id}`)")
        st.markdown(
            """
            Instead of fixed sine/cosine formulas, GPT-2 and DistilGPT2 use **Learned Positional Embeddings** (`wpe`).
            These are weights randomly initialized and trained via backpropagation alongside the rest of the model.
            """
        )

        model = get_gpt2_model(active_model_id)
        # Extract wpe: shape [max_positions, hidden_dim], e.g. [1024, 768]
        wpe_matrix = model.transformer.wpe.weight.detach().cpu().numpy()
        max_pos, hidden_dim = wpe_matrix.shape

        col_w1, col_w2, col_w3 = st.columns(3)
        with col_w1:
            st.metric("Max Context Window", f"{max_pos} tokens")
        with col_w2:
            st.metric("Hidden Dimension", hidden_dim)
        with col_w3:
            st.metric("Learned WPE Params", f"{(max_pos * hidden_dim) / 1e3:.1f} K")

        st.markdown("**Inspect First 40 Positions × First 40 Dimensions of GPT-2's Learned `wpe`:**")
        fig_wpe = px.imshow(
            wpe_matrix[:40, :40],
            x=[f"Dim {i}" for i in range(40)],
            y=[f"Pos {p}" for p in range(40)],
            color_continuous_scale="Viridis",
            labels=dict(x="Dimension", y="Position", color="Learned Weight"),
            title=f"Learned Positional Weights in {active_model_id}"
        )
        fig_wpe.update_layout(height=400)
        st.plotly_chart(fig_wpe, use_container_width=True)

    # =========================================================================
    # TAB 3: Vector Addition Demo (Token + Position)
    # =========================================================================
    with tab_addition:
        st.subheader("3. Interactive Vector Addition: Input = Token + Positional Embedding")
        st.markdown(
            """
            Watch what happens when the exact same token appears at **two different positions** in a sentence.
            Without positional encoding, their vectors would be identical. 
            With positional encoding added, their final vectors become distinct!
            """
        )

        sample_sent = st.text_input(
            "Sentence with Repeated Words:",
            value="The dog saw another dog running in the park."
        )

        tokenizer = get_gpt2_tokenizer(active_model_id)
        model = get_gpt2_model(active_model_id)

        tokens_pt = tokenizer(sample_sent, return_tensors="pt")
        input_ids = tokens_pt["input_ids"][0]
        token_strs = [format_token_display_string(tokenizer.decode([tid])) for tid in input_ids]

        with torch.no_grad():
            wte_vecs = model.transformer.wte(input_ids).cpu().numpy()  # [seq_len, 768]
            positions = torch.arange(len(input_ids))
            wpe_vecs = model.transformer.wpe(positions).cpu().numpy()  # [seq_len, 768]
            combined_vecs = wte_vecs + wpe_vecs                        # [seq_len, 768]

        # Let user compare two token positions
        pos1 = st.selectbox("Select Position 1:", options=list(range(len(token_strs))), index=1, format_func=lambda i: f"Pos {i}: '{token_strs[i]}'")
        pos2 = st.selectbox("Select Position 2:", options=list(range(len(token_strs))), index=min(4, len(token_strs)-1), format_func=lambda i: f"Pos {i}: '{token_strs[i]}'")

        v_tok1, v_tok2 = wte_vecs[pos1], wte_vecs[pos2]
        v_comb1, v_comb2 = combined_vecs[pos1], combined_vecs[pos2]

        # Cosine similarities
        cos_tok = float(np.dot(v_tok1, v_tok2) / (np.linalg.norm(v_tok1) * np.linalg.norm(v_tok2)))
        cos_comb = float(np.dot(v_comb1, v_comb2) / (np.linalg.norm(v_comb1) * np.linalg.norm(v_comb2)))

        c_col1, c_col2 = st.columns(2)
        with c_col1:
            st.metric(
                "Raw Token Cosine Similarity (E_token)",
                f"{cos_tok:.4f}",
                help="Similarity before adding positional encoding."
            )
            if token_strs[pos1] == token_strs[pos2]:
                st.caption("✨ Exactly 1.0 because both are the identical subword token!")
        with c_col2:
            st.metric(
                "Combined Cosine Similarity (E_token + E_pos)",
                f"{cos_comb:.4f}",
                delta=f"{cos_comb - cos_tok:.4f}",
                help="Similarity after injecting positional information."
            )
            st.caption("Notice how position encoding disambiguates their roles in the sequence!")

    # ---------------------------------------------------------
    # Teacher's Corner & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Positional Encoding Deep Dive (Viva Notes)"):
        st.markdown(
            """
            ### 1. Why Sinusoidal Formulas in Vaswani et al. (2017)?
            The authors chose sine and cosine because for any fixed offset $k$, $PE_{pos+k}$ can be represented as a **linear function** of $PE_{pos}$:
            $$\\begin{pmatrix} \\sin(\\omega (pos+k)) \\\\ \\cos(\\omega (pos+k)) \\end{pmatrix} = 
              \\begin{pmatrix} \\cos(\\omega k) & \\sin(\\omega k) \\\\ -\\sin(\\omega k) & \\cos(\\omega k) \\end{pmatrix}
              \\begin{pmatrix} \\sin(\\omega pos) \\\\ \\cos(\\omega pos) \\end{pmatrix}$$
            This allows self-attention to easily learn to attend by relative distances!

            ---

            ### 2. Evolution of Positional Encodings
            1. **Absolute Sinusoidal (Attention Is All You Need, 2017):** Deterministic sine/cosine waves added to token vectors.
            2. **Learned Absolute (GPT-2, BERT, 2018-2019):** Lookup table `wpe` trained with SGD. Downside: cannot generalize beyond the maximum training context length (e.g. 1024 tokens).
            3. **Rotary Position Embedding (RoPE - LLaMA, Mistral, 2023+):** Rotates the Query and Key vectors in 2D complex coordinate planes by an angle proportional to position index:
               $$q_m^T k_n = (R_{\\Theta, m} q)^T (R_{\\Theta, n} k) = q^T R_{\\Theta, n-m} k$$
               Natural relative distance decay, zero parameter overhead, supports context extension techniques (YaRN, RoPE scaling).
            """
        )
