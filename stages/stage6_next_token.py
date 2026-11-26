"""
Stage 6: Next-Token Prediction & Interactive Sampling
Visualizes:
1. Unembedding: Hidden states -> Logits -> Softmax probabilities
2. Live distribution reshaping via Temperature, Top-K, and Top-P (Nucleus) sliders
3. Top-10 next-token candidate bar chart
4. Step-by-step interactive token generator
5. Viva notes on decoding strategies
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import torch
import torch.nn.functional as F

from utils.model_loader import get_gpt2_tokenizer, get_gpt2_model
from utils.text_utils import validate_input_text, format_token_display_string


def apply_sampling_filters(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0
) -> torch.Tensor:
    """
    Applies temperature scaling, top-k filtering, and top-p (nucleus) filtering to raw logits.
    """
    # 1. Temperature scaling
    scaled_logits = logits / max(temperature, 1e-4)

    # 2. Top-K filtering
    if top_k > 0:
        top_k = min(top_k, scaled_logits.size(-1))
        # Keep only top-k logits, set others to -inf
        values, _ = torch.topk(scaled_logits, top_k)
        min_value = values[-1]
        scaled_logits[scaled_logits < min_value] = -float("Inf")

    # 3. Top-P (Nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to keep the first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        scaled_logits[indices_to_remove] = -float("Inf")

    return scaled_logits


def render_stage6(active_model_id: str):
    st.markdown("## 🎲 Stage 6: Next-Token Prediction & Sampling")
    st.markdown(
        """
        > **Core Concept:** An LLM does not generate full paragraphs at once. 
        > It is an autoregressive machine that predicts **one token at a time**. 
        > The final hidden vector $\\vec{h}_N$ is multiplied by the unembedding matrix $W_U$ to produce **logits**, 
        > which are turned into probabilities via Softmax:
        > $$P(w_i) = \\frac{\\exp(z_i / T)}{\\sum_j \\exp(z_j / T)}$$
        """
    )

    tokenizer = get_gpt2_tokenizer(active_model_id)
    model = get_gpt2_model(active_model_id)

    tab_sliders, tab_step_gen = st.tabs([
        "🎛️ 1. Live Probability Distribution Shaper",
        "🐾 2. Step-by-Step Interactive Generator"
    ])

    # =========================================================================
    # TAB 1: Live Sampling Sliders & Probability Chart
    # =========================================================================
    with tab_sliders:
        st.subheader("1. Interactive Probability Distribution Shaper")
        st.caption("Adjust Temperature, Top-K, and Top-P to observe in real-time how they reshape the candidate pool.")

        prompt = st.text_input(
            "Prompt Prefix:",
            value="The capital of France is",
            key="stage6_prompt_prefix"
        )

        val = validate_input_text(prompt)
        if not val.text:
            st.info("Please enter a prompt.")
            return

        # Sliders
        col_t, col_k, col_p = st.columns(3)
        with col_t:
            temperature = st.slider("Temperature (T):", min_value=0.1, max_value=2.0, value=0.7, step=0.05)
        with col_k:
            top_k = st.slider("Top-K Filter:", min_value=0, max_value=50, value=10, help="0 means disabled")
        with col_p:
            top_p = st.slider("Top-P (Nucleus) Filter:", min_value=0.1, max_value=1.0, value=0.9, step=0.05)

        # Forward pass to get next-token logits
        inputs = tokenizer(val.text, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            # Logits for the final token position: shape [vocab_size]
            next_token_logits = outputs.logits[0, -1, :].clone()

        # Apply sampling filters
        filtered_logits = apply_sampling_filters(
            next_token_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        filtered_probs = F.softmax(filtered_logits, dim=-1).cpu().numpy()

        # Extract top 10 candidates
        top_indices = np.argsort(filtered_probs)[::-1][:10]
        top_candidates = []
        for idx in top_indices:
            prob = float(filtered_probs[idx])
            if prob > 0:
                raw_tok = tokenizer.decode([idx])
                disp_tok = format_token_display_string(raw_tok)
                top_candidates.append({
                    "Token": repr(disp_tok),
                    "Token ID": int(idx),
                    "Probability": round(prob, 4),
                    "Percentage": f"{prob * 100:.2f}%"
                })

        cand_df = pd.DataFrame(top_candidates)

        c_chart, c_table = st.columns([3, 2])
        with c_chart:
            fig_cand = px.bar(
                cand_df,
                x="Token",
                y="Probability",
                text="Percentage",
                color="Probability",
                color_continuous_scale="Purp",
                title=f"Top Next-Token Candidates (T={temperature}, K={top_k}, P={top_p})"
            )
            fig_cand.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0))
            fig_cand.update_traces(textposition="outside")
            st.plotly_chart(fig_cand, use_container_width=True)

        with c_table:
            st.markdown("**Candidate Table:**")
            st.dataframe(cand_df[["Token", "Token ID", "Percentage"]], use_container_width=True)

    # =========================================================================
    # TAB 2: Step-by-Step Interactive Generator
    # =========================================================================
    with tab_step_gen:
        st.subheader("2. Step-by-Step Autoregressive Token Generator")
        st.markdown(
            """
            Click **"Generate Next Token"** to advance the model by exactly one step. 
            Observe how the model appends the chosen token to its context and recomputes new logits for the subsequent position.
            """
        )

        if "gen_text" not in st.session_state:
            st.session_state.gen_text = "Once upon a time in a deep forest, a small"
        if "gen_history" not in st.session_state:
            st.session_state.gen_history = []

        col_b1, col_b2, col_b3 = st.columns([2, 1, 1])
        with col_b1:
            curr_text = st.text_area("Current Context Window:", value=st.session_state.gen_text, height=70)
        with col_b2:
            step_temp = st.slider("Step Temp:", min_value=0.1, max_value=1.5, value=0.7, step=0.1, key="step_t")
        with col_b3:
            st.write("")
            st.write("")
            step_btn = st.button("▶️ Generate Next Token", use_container_width=True)
            reset_btn = st.button("🔄 Reset Context", use_container_width=True)

        if reset_btn:
            st.session_state.gen_text = "Once upon a time in a deep forest, a small"
            st.session_state.gen_history = []
            st.rerun()

        if step_btn:
            inputs = tokenizer(st.session_state.gen_text, return_tensors="pt")
            with torch.no_grad():
                out = model(**inputs)
                logits = out.logits[0, -1, :]

            # Filter with temperature and top-k=20
            scaled = apply_sampling_filters(logits, temperature=step_temp, top_k=20, top_p=0.9)
            probs = F.softmax(scaled, dim=-1)

            # Sample next token
            next_tid = int(torch.multinomial(probs, num_samples=1).item())
            next_token_str = tokenizer.decode([next_tid])
            token_prob = float(probs[next_tid].item())

            # Append to session state
            st.session_state.gen_text += next_token_str
            st.session_state.gen_history.append({
                "Step": len(st.session_state.gen_history) + 1,
                "Chosen Token": repr(format_token_display_string(next_token_str)),
                "Token ID": next_tid,
                "Probability": f"{token_prob * 100:.1f}%"
            })
            st.rerun()

        if st.session_state.gen_history:
            st.markdown("**Generation History (Token by Token):**")
            st.dataframe(pd.DataFrame(st.session_state.gen_history), use_container_width=True)

    # ---------------------------------------------------------
    # Teacher's Corner & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Decoding Strategies & Sampling Math (Viva Notes)"):
        st.markdown(
            """
            ### 1. Temperature Scaling Math
            $$P(w_i) = \\frac{\\exp(z_i / T)}{\\sum_j \\exp(z_j / T)}$$
            - **Low Temperature ($T \\to 0$):** Differences between logits are magnified. As $T \\to 0$, the distribution collapses to an argmax one-hot vector (Greedy Search: 100% deterministic, repetitive).
            - **$T = 1.0$:** Standard unmodified model distribution.
            - **High Temperature ($T > 1.0$):** Smooths the distribution toward uniform random noise, introducing higher entropy, creative outputs, and occasional gibberish.

            ---

            ### 2. Top-K vs Top-P (Nucleus Sampling)
            - **Top-K:** Keeps a fixed number $K$ of most likely tokens. Downside: If the context is open-ended, $K$ may be too small; if context is strictly constrained (e.g. *"The capital of France is ___"*), $K=50$ includes completely irrelevant tokens.
            - **Top-P (Nucleus Sampling - Holtzman et al. 2019):** Dynamically adapts the candidate set size! Takes the minimum set of tokens whose cumulative probability exceeds $P$ (e.g. 0.9). In high-certainty contexts, the pool shrinks to 1 or 2 tokens; in open-ended contexts, the pool expands.

            ---

            ### 3. Viva & Interview Questions
            - **Q: Why is temperature applied before Softmax rather than after?**  
              *A:* Applying temperature to logits ($z / T$) scales the exponents in Softmax. If applied after softmax, probabilities would no longer be properly normalized and wouldn't reflect maximum-likelihood probability theory.
            - **Q: What is the Unembedding Matrix?**  
              *A:* The projection matrix $W_U \\in \\mathbb{R}^{D \\times |V|}$ that maps the final hidden state vector back to vocabulary logit space. In many models (including GPT-2), **Weight Tying** is used: $W_U = W_E^T$, saving millions of parameters!
            """
        )
