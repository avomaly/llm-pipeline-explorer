"""
Stage 8: End-to-End Pipeline Summary & Viva Examination Master Guide
Provides:
1. Full end-to-end trace running one sentence through all stages simultaneously:
   Raw Text -> Tokenizer -> Token IDs -> Embedding Matrix -> Positional Encoding
   -> Multi-Head Attention -> Unembedding -> Next-Token Probabilities
2. Master Viva Examination Cheat Sheet with answers to high-yield professor questions
"""

import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from utils.model_loader import get_gpt2_tokenizer, get_gpt2_model
from utils.text_utils import validate_input_text, render_token_badges, format_token_display_string


def render_stage8(active_model_id: str):
    st.markdown("## 📊 Stage 8: Pipeline Summary & Viva Examination Master Guide")
    st.markdown(
        """
        > **The Grand Tour:** Here, we trace **one single sentence** through every single stage 
        > of the LLM pipeline end-to-end: from raw characters to tokenizer, embedding lookup, 
        > positional encoding, self-attention, and next-token probability distribution.
        """
    )

    tab_trace, tab_viva = st.tabs([
        "🔄 1. End-to-End Pipeline Trace",
        "🎓 2. Master Viva Cheat Sheet & Trap Questions"
    ])

    # =========================================================================
    # TAB 1: End-to-End Pipeline Trace
    # =========================================================================
    with tab_trace:
        st.subheader("1. Run a Sentence Through the Entire LLM Architecture")

        input_sentence = st.text_input(
            "Input Sentence to Trace:",
            value="Artificial intelligence models understand text through vectors",
            key="stage8_trace_input"
        )

        val = validate_input_text(input_sentence, max_chars=120)
        if not val.text:
            st.info("Please enter a sentence.")
            return

        clean_text = val.text
        tokenizer = get_gpt2_tokenizer(active_model_id)
        model = get_gpt2_model(active_model_id)

        # -----------------------------
        # Step 1: Raw Characters
        # -----------------------------
        st.markdown("### Step 1: Raw String")
        s1_c1, s1_c2 = st.columns(2)
        with s1_c1:
            st.code(clean_text, language="text")
        with s1_c2:
            st.metric("Character Count", len(clean_text))

        # -----------------------------
        # Step 2: Tokenization
        # -----------------------------
        st.markdown("### Step 2: Tokenization (Byte-Level BPE)")
        inputs = tokenizer(clean_text, return_tensors="pt")
        input_ids = inputs["input_ids"][0]
        token_strs = [format_token_display_string(tokenizer.decode([tid])) for tid in input_ids]
        raw_hf_toks = tokenizer.convert_ids_to_tokens(input_ids)

        s2_c1, s2_c2 = st.columns([3, 1])
        with s2_c1:
            st.markdown(render_token_badges(raw_hf_toks, input_ids.tolist()), unsafe_allow_html=True)
        with s2_c2:
            st.metric("Total Tokens", len(input_ids))
            st.metric("Chars / Token", f"{len(clean_text) / len(input_ids):.2f}")

        # -----------------------------
        # Step 3: Token Embedding Matrix (wte)
        # -----------------------------
        st.markdown("### Step 3: Token Embeddings ($W_E$)")
        with torch.no_grad():
            wte_vecs = model.transformer.wte(input_ids).cpu().numpy()  # [N, 768]
        
        st.write(
            f"Mapped `{len(input_ids)}` token IDs into dense vectors of dimension **`{wte_vecs.shape[1]}`**. "
            f"Tensor shape: `[{wte_vecs.shape[0]}, {wte_vecs.shape[1]}]`."
        )
        sample_vec_preview = [round(float(v), 3) for v in wte_vecs[0, :6]]
        st.caption(f"First token vector `'{token_strs[0]}'` (first 6 dims): `{sample_vec_preview}...`")

        # -----------------------------
        # Step 4: Positional Encoding (wpe) & Addition
        # -----------------------------
        st.markdown("### Step 4: Positional Encoding ($W_{PE}$) & Vector Sum")
        positions = torch.arange(len(input_ids))
        with torch.no_grad():
            wpe_vecs = model.transformer.wpe(positions).cpu().numpy()  # [N, 768]
            combined = wte_vecs + wpe_vecs

        st.latex(r"\vec{X}_0 = \vec{E}_{\text{token}} + \vec{E}_{\text{pos}} \in \mathbb{R}^{N \times 768}")
        st.caption("Each token's semantic vector is now combined with its sequence position.")

        # -----------------------------
        # Step 5: Multi-Head Self-Attention
        # -----------------------------
        st.markdown("### Step 5: Multi-Head Self-Attention Layers")
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            n_layers = len(attentions)

        st.write(
            f"Processed through **{n_layers} Transformer Blocks** with residual connections and layer normalization. "
            f"Each token attended to prior tokens across {attentions[0].shape[1]} attention heads."
        )

        # -----------------------------
        # Step 6: Logits & Next-Token Sampling
        # -----------------------------
        st.markdown("### Step 6: Unembedding Head & Next-Token Distribution")
        with torch.no_grad():
            last_logits = outputs.logits[0, -1, :]
            top_probs, top_indices = torch.topk(F.softmax(last_logits, dim=-1), 5)

        pred_rows = []
        for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
            pred_tok = tokenizer.decode([idx])
            pred_rows.append({
                "Predicted Candidate": repr(format_token_display_string(pred_tok)),
                "Token ID": idx,
                "Probability": f"{p * 100:.2f}%"
            })

        st.table(pd.DataFrame(pred_rows))

    # =========================================================================
    # TAB 2: Master Viva Cheat Sheet
    # =========================================================================
    with tab_viva:
        st.subheader("🎓 Master Viva Cheat Sheet (BTech AIML Exam Guide)")
        st.caption("Common examiner traps, fundamental formulas, and polished technical answers.")

        # Stage 1
        with st.expander("📌 Viva Questions: Tokenization & BPE", expanded=True):
            st.markdown(
                """
                - **Q: Why don't modern LLMs use character-level or word-level tokenization?**  
                  *Answer:* Character tokenization causes sequence lengths to explode by 4x-5x, making $O(N^2)$ self-attention too expensive. Word tokenization produces an unbounded vocabulary (millions of words) and suffers from the Out-Of-Vocabulary (OOV) problem for new or misspelled words. Subword tokenization (BPE) finds the optimal Pareto balance.
                - **Q: How does Byte-Level BPE in GPT-2 eliminate OOV tokens completely?**  
                  *Answer:* Instead of arbitrary Unicode characters, the base alphabet consists strictly of the **256 fundamental bytes of UTF-8** ($0x00 \dots 0xFF$). Because any text, emoji, or symbol in the world can be represented by 1 to 4 UTF-8 bytes, every input sequence can be encoded without an `<UNK>` token.
                - **Q: What is the meaning of the `Ġ` character in tokenizer outputs?**  
                  *Answer:* `Ġ` (Unicode U+0120) is Hugging Face's visual replacement for a leading space character. In GPT-2, spaces are merged with the subsequent word (e.g. `' apple'` is one token `Ġapple`).
                """
            )

        # Stage 2 & 3
        with st.expander("📌 Viva Questions: Embeddings & Vector Space", expanded=False):
            st.markdown(
                """
                - **Q: Are the initial token embeddings in an LLM contextual or context-free?**  
                  *Answer:* The initial lookup matrix $W_E$ is **context-free**. The token `'bank'` has the exact same vector regardless of whether it appears in *"river bank"* or *"investment bank"*. It only becomes contextual after passing through the Self-Attention layers!
                - **Q: Why does vector analogy arithmetic ($v_{\\text{king}} - v_{\\text{man}} + v_{\\text{woman}} \\approx v_{\\text{queen}}$) work?**  
                  *Answer:* High-dimensional neural word embeddings naturally capture relational transformations (such as gender or grammatical tense) as linear directional offset vectors in the manifold.
                - **Q: What is the difference between PCA, t-SNE, and UMAP for embedding visualization?**  
                  *Answer:* PCA is a deterministic linear projection that maximizes global variance. t-SNE is a non-linear probabilistic technique that preserves tight local neighborhoods. UMAP is based on Riemannian geometry and topological data analysis, preserving both local clustering and global distances much faster than t-SNE.
                """
            )

        # Stage 4 & 5
        with st.expander("📌 Viva Questions: Positional Encoding & Self-Attention", expanded=False):
            st.markdown(
                """
                - **Q: Why does Self-Attention require positional encodings?**  
                  *Answer:* The self-attention operation is **permutation invariant**: $\\sum_j \\alpha_{ij} V_j$ computes a weighted set sum that does not depend on the order of tokens. Without positional encoding, *"cat ate fish"* and *"fish ate cat"* would produce identical initial representations.
                - **Q: Why do we divide by $\\sqrt{d_k}$ in the scaled dot-product attention?**  
                  *Answer:* For two random independent vectors with mean 0 and variance 1, their dot product has variance $d_k$. For large dimensions (e.g. $d_k = 64$), large dot products push the Softmax function into saturation regions where gradients vanish. Dividing by $\\sqrt{d_k}$ stabilizes the variance back to 1.
                - **Q: What is the purpose of the Causal Mask in GPT models?**  
                  *Answer:* GPT is an autoregressive decoder. The causal mask sets all future attention positions to $-\\infty$ ($M_{ij} = -\\infty$ for $j > i$). Since $\\exp(-\\infty) = 0$, attention weights to future tokens are strictly zero, preventing the model from looking ahead during generation.
                """
            )

        # Stage 6 & 7
        with st.expander("📌 Viva Questions: Generation Sampling & Semantic Retrieval (RAG)", expanded=False):
            st.markdown(
                """
                - **Q: Why apply Temperature before Softmax rather than multiplying probabilities afterward?**  
                  *Answer:* Temperature divides the logits ($z_i / T$) inside the exponential $\\exp(z_i / T)$. This mathematically controls the entropy of the Gibbs/Boltzmann distribution while ensuring the probabilities remain correctly normalized by the partition function $\\sum_j \\exp(z_j / T)$.
                - **Q: Why is Nucleus (Top-P) sampling preferred over static Top-K?**  
                  *Answer:* In high-certainty contexts (e.g. *"The capital of France is ___"*), the correct answer dominates and the candidate set should only have 1 or 2 tokens. In open-ended creative contexts, the candidate set should expand. Top-P dynamically adjusts the candidate pool size based on the cumulative probability mass.
                - **Q: What is the difference between a Bi-Encoder and a Cross-Encoder in RAG?**  
                  *Answer:* A Bi-Encoder embeds queries and documents separately into fixed vectors, allowing lightning-fast sub-millisecond retrieval with approximate nearest neighbor (ANN) indexes. A Cross-Encoder processes `Query + Document` together through all self-attention layers, capturing token-level interactions for superior accuracy, but is too computationally expensive for initial large-scale retrieval.
                """
            )
