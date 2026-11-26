"""
Stage 5: Multi-Head Self-Attention in 3D
Extracts live attention weights from distilgpt2 / gpt2:
- Layer and Head selector
- 2D Attention Heatmap (Query x Key) with causal mask visualization
- 3D Attention Landscape (Plotly 3D Surface: tokens on X/Y, weight as Z height)
- Mathematical breakdown of Q, K, V projections and scaled dot-product
- Head specialization analysis & viva notes
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import torch

from utils.model_loader import get_gpt2_tokenizer, get_gpt2_model
from utils.plotting_3d import plot_attention_3d
from utils.text_utils import validate_input_text, format_token_display_string


def render_stage5(active_model_id: str):
    st.markdown("## 👁️ Stage 5: Multi-Head Self-Attention — The Core Transformer Engine")
    st.markdown(
        """
        > **Core Concept:** Self-Attention enables every token to "look at" and gather information from 
        > every other token in the sequence. Each token asks a **Query** ($Q$), compares it with every token's **Key** ($K$), 
        > and weights their **Value** vectors ($V$) using scaled dot-product softmax:
        > $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V$$
        """
    )

    sample_prompt = st.text_input(
        "Input Sequence for Attention Analysis:",
        value="The animal didn't cross the street because it was too tired.",
        help="Notice how the word 'it' attends to 'animal' across attention heads."
    )

    val_res = validate_input_text(sample_prompt, max_chars=120)
    if not val_res.text:
        st.info("Please enter a non-empty text prompt.")
        return

    clean_text = val_res.text

    tokenizer = get_gpt2_tokenizer(active_model_id)
    model = get_gpt2_model(active_model_id)

    # Tokenize input
    inputs = tokenizer(clean_text, return_tensors="pt")
    input_ids = inputs["input_ids"]
    raw_tokens = [tokenizer.decode([tid]) for tid in input_ids[0]]
    display_tokens = [format_token_display_string(t) for t in raw_tokens]
    seq_len = len(display_tokens)

    # Forward pass with output_attentions=True
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        # outputs.attentions is a tuple of shape (n_layers, batch_size, n_heads, seq_len, seq_len)
        attentions = outputs.attentions

    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]

    # Controls: Layer and Head Selector
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 2])
    with ctrl_col1:
        selected_layer = st.slider(f"Layer (0 to {n_layers - 1}):", min_value=0, max_value=n_layers - 1, value=n_layers - 1)
    with ctrl_col2:
        selected_head = st.slider(f"Head (0 to {n_heads - 1}):", min_value=0, max_value=n_heads - 1, value=2)
    with ctrl_col3:
        st.metric("Total Attention Heads", f"{n_layers * n_heads} ({n_layers}L × {n_heads}H)")

    # Extract 2D matrix for chosen layer and head: shape (seq_len, seq_len)
    attn_matrix = attentions[selected_layer][0, selected_head].cpu().numpy()

    tab_3d, tab_2d, tab_inspect = st.tabs([
        "🏔️ 1. 3D Attention Landscape",
        "🗺️ 2. 2D Attention Heatmap & Causal Mask",
        "🔍 3. Head Specialization & Query Inspector"
    ])

    # =========================================================================
    # TAB 1: 3D Attention Landscape
    # =========================================================================
    with tab_3d:
        st.subheader("3D Self-Attention Landscape")
        st.caption(
            "X-axis: Query token | Y-axis: Key token | Z-axis: Attention weight (Softmax probability). "
            "Rotate the plot to view the attention peaks and causal mask boundary."
        )

        fig_attn_3d = plot_attention_3d(
            attention_weights=attn_matrix,
            tokens=display_tokens,
            title=f"Layer {selected_layer}, Head {selected_head} Attention Landscape"
        )
        st.plotly_chart(fig_attn_3d, use_container_width=True)

    # =========================================================================
    # TAB 2: 2D Heatmap & Causal Mask
    # =========================================================================
    with tab_2d:
        st.subheader(f"2D Attention Matrix: Layer {selected_layer}, Head {selected_head}")
        st.markdown(
            """
            Notice the **lower-triangular shape**: In autoregressive models like GPT-2, 
            a **causal mask** sets future positions to $-\\infty$ before softmax. 
            A token at position $i$ can only attend to keys $j \\le i$.
            """
        )

        fig_heat = px.imshow(
            attn_matrix,
            x=display_tokens,
            y=display_tokens,
            color_continuous_scale="Magma",
            zmin=0.0,
            zmax=1.0,
            labels=dict(x="Key (attended to)", y="Query (attending)", color="Weight"),
            title=f"Attention Weights: Layer {selected_layer}, Head {selected_head}"
        )
        fig_heat.update_layout(height=450)
        st.plotly_chart(fig_heat, use_container_width=True)

    # =========================================================================
    # TAB 3: Query Inspector & Head Specialization
    # =========================================================================
    with tab_inspect:
        st.subheader("Single Token Attention Breakdown")
        chosen_token_idx = st.selectbox(
            "Select Query Token to inspect:",
            options=list(range(seq_len)),
            index=min(9, seq_len - 1),
            format_func=lambda i: f"Pos {i}: '{display_tokens[i]}'"
        )

        weights_for_token = attn_matrix[chosen_token_idx, :chosen_token_idx + 1]
        attended_keys = display_tokens[:chosen_token_idx + 1]

        token_attn_df = pd.DataFrame({
            "Key Token": attended_keys,
            "Attention Weight": weights_for_token
        }).sort_values(by="Attention Weight", ascending=False)

        st.markdown(f"**Where does token `'{display_tokens[chosen_token_idx]}'` send its attention?**")
        fig_bar = px.bar(
            token_attn_df,
            x="Key Token",
            y="Attention Weight",
            color="Attention Weight",
            color_continuous_scale="Magma",
            title=f"Attention Distribution for Query: '{display_tokens[chosen_token_idx]}'"
        )
        fig_bar.update_layout(height=320)
        st.plotly_chart(fig_bar, use_container_width=True)

    # ---------------------------------------------------------
    # Teacher's Corner & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Why Scaled Dot-Product & Multi-Head Attention? (Viva Notes)"):
        st.markdown(
            """
            ### 1. The Scaled Dot-Product Formula
            $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V$$
            - **Why divide by $\\sqrt{d_k}$? (High-yield viva trap):**  
              For two independent zero-mean, unit-variance vectors of dimension $d_k$, their dot product has mean $0$ and **variance $d_k$**.  
              For large $d_k$ (e.g. 64 or 128), large dot products would push the Softmax function into regions with extremely small gradients (gradient vanishing). Dividing by $\\sqrt{d_k}$ normalizes the variance back to $1.0$, stabilizing training.

            ---

            ### 2. Why Multiple Heads (Multi-Head Attention)?
            - Single-head attention forces the model to average over all relationships.
            - With $H$ heads (e.g. $12$ heads in GPT-2 with $d_k = 768 / 12 = 64$ each):
              - Head A learns **previous token syntax**
              - Head B learns **noun-pronoun coreference** (`'it'` $\\to$ `'animal'`)
              - Head C learns **verb-object dependencies**
            - Each head projects $X$ into a distinct subspace using unique projection matrices $W_i^Q, W_i^K, W_i^V$.

            ---

            ### 3. Autoregressive Causal Masking
            - In encoder models (like BERT), attention is bidirectional: all tokens attend to all tokens ($N \\times N$).
            - In causal decoder models (GPT-2, GPT-4, LLaMA), we set future keys to $-\\infty$:
              $$M_{ij} = \\begin{cases} 0 & \\text{if } j \\le i \\\\ -\\infty & \\text{if } j > i \\end{cases}$$
              Since $e^{-\\infty} = 0$, the probability of attending to future tokens is strictly **zero**, preventing the model from cheating by looking ahead during generation.
            """
        )
