"""
Stage 3: 3D Embedding Visualization & Semantic Geometry
Visualizes high-dimensional embeddings in rotatable 3D space:
- Switchable reduction via PCA, t-SNE, and UMAP
- Semantic clustering by category (Animals, Countries, Verbs, Tech, Royalty)
- 3D Vector Analogy Arithmetic (king - man + woman ≈ queen) with 3D arrows
- Cosine similarity heatmap & nearest-neighbor search
- Viva / interview notes
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import torch

from utils.model_loader import get_gpt2_tokenizer, get_gpt2_model, get_sentence_transformer
from utils.reduction import reduce_to_3d
from utils.plotting_3d import plot_3d_embeddings, plot_3d_analogy


# Pre-defined semantic clusters for AIML educational demonstration
PRESET_CLUSTERS = {
    "Animals": ["dog", "puppy", "cat", "kitten", "lion", "tiger", "wolf", "bear", "elephant"],
    "Countries & Cities": ["france", "paris", "germany", "berlin", "japan", "tokyo", "italy", "rome"],
    "Verbs & Actions": ["run", "sprint", "walk", "jump", "swim", "fly", "climb"],
    "Computer Tech": ["computer", "python", "algorithm", "database", "server", "code", "software"],
    "Royalty": ["king", "queen", "prince", "princess", "monarch", "emperor"]
}


def get_token_vector(word: str, tokenizer, wte_matrix) -> np.ndarray:
    """
    Extracts the embedding vector for a single word from the GPT-2 embedding matrix.
    Adds leading whitespace to capture full word representations.
    """
    # Use leading whitespace ' word' as GPT-2 represents standalone words with leading space
    token_ids = tokenizer.encode(f" {word.strip()}", add_special_tokens=False)
    if not token_ids:
        token_ids = tokenizer.encode(word.strip(), add_special_tokens=False)
    
    # If word splits into multiple subwords, average them
    with torch.no_grad():
        vecs = wte_matrix[token_ids].numpy()
        return np.mean(vecs, axis=0)


def render_stage3(active_model_id: str):
    st.markdown("## 🌐 Stage 3: 3D Semantic Space — Vector Geometry & Analogies")
    st.markdown(
        """
        > **Core Concept:** Words with similar meanings or contexts are mapped to nearby 
        > coordinates in the $D$-dimensional embedding space. By using **Dimensionality Reduction** 
        >(PCA, t-SNE, UMAP), we project these vectors into 3D without losing their fundamental cluster structure.
        """
    )

    tokenizer = get_gpt2_tokenizer(active_model_id)
    model = get_gpt2_model(active_model_id)
    wte_matrix = model.transformer.wte.weight.detach().cpu()

    tab_explore, tab_analogy, tab_similarity = st.tabs([
        "📍 1. 3D Cluster Visualizer",
        "🏹 2. Word Analogy in 3D (king - man + woman ≈ queen)",
        "🔥 3. Cosine Similarity & Nearest Neighbors"
    ])

    # =========================================================================
    # TAB 1: 3D Cluster Visualizer
    # =========================================================================
    with tab_explore:
        st.subheader("Interactive 3D Semantic Embedding Explorer")

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 2])
        with col_ctrl1:
            method = st.selectbox(
                "Reduction Algorithm:",
                options=["PCA", "t-SNE", "UMAP"],
                index=0,
                help="PCA: Preserves global linear variance. t-SNE: Preserves local neighborhoods. UMAP: Balances local and global geometry."
            )
        with col_ctrl2:
            perplexity = st.slider("t-SNE Perplexity:", min_value=2, max_value=20, value=7)
        with col_ctrl3:
            n_neighbors = st.slider("UMAP Neighbors:", min_value=2, max_value=15, value=5)

        # Select clusters to include
        selected_cats = st.multiselect(
            "Select Semantic Categories to Display:",
            options=list(PRESET_CLUSTERS.keys()),
            default=["Animals", "Countries & Cities", "Computer Tech", "Royalty"]
        )

        custom_words_input = st.text_input(
            "Add Custom Words (comma-separated):",
            value="robot, neural, galaxy, pizza",
            help="Type custom words to plot alongside the clusters."
        )

        # Gather words and categories
        words_list = []
        categories_list = []
        for cat in selected_cats:
            for w in PRESET_CLUSTERS[cat]:
                words_list.append(w)
                categories_list.append(cat)

        if custom_words_input:
            custom_words = [w.strip() for w in custom_words_input.split(",") if w.strip()]
            for cw in custom_words:
                words_list.append(cw)
                categories_list.append("Custom Words")

        if len(words_list) < 3:
            st.warning("Please select at least 3 words to generate a 3D projection.")
        else:
            # Extract high-dimensional vectors
            vectors = np.array([get_token_vector(w, tokenizer, wte_matrix) for w in words_list])

            # Reduce to 3D
            coords_3d = reduce_to_3d(
                vectors,
                method=method,
                perplexity=perplexity,
                n_neighbors=n_neighbors,
                random_state=42
            )

            # Render 3D Plotly Figure
            fig_3d = plot_3d_embeddings(
                coords_3d=coords_3d,
                labels=words_list,
                categories=categories_list,
                title=f"3D Word Embedding Space ({method} Reduction)"
            )
            st.plotly_chart(fig_3d, use_container_width=True)
            st.caption("💡 *Tip: Click and drag to rotate the 3D plot in any direction. Scroll to zoom in/out. Double-click to reset view.*")

    # =========================================================================
    # TAB 2: Word Analogy in 3D
    # =========================================================================
    with tab_analogy:
        st.subheader("Word Analogy: Linear Vector Arithmetic in 3D")
        st.markdown(
            """
            In dense embedding spaces, semantic relationships often manifest as **linear directional offsets**:
            $$\\vec{v}_{\\text{king}} - \\vec{v}_{\\text{man}} \\approx \\vec{v}_{\\text{queen}} - \\vec{v}_{\\text{woman}} 
            \\implies \\vec{v}_{\\text{target}} = \\vec{v}_{\\text{king}} - \\vec{v}_{\\text{man}} + \\vec{v}_{\\text{woman}}$$
            Below, we calculate this directly from the model's embedding matrix and draw the vectors in 3D!
            """
        )

        an_col1, an_col2, an_col3, an_col4 = st.columns(4)
        with an_col1:
            w_a = st.text_input("Word A (+):", value="king")
        with an_col2:
            w_b = st.text_input("Word B (-):", value="man")
        with an_col3:
            w_c = st.text_input("Word C (+):", value="woman")
        with an_col4:
            expected = st.text_input("Target (~):", value="queen")

        analogy_words = [w_a, w_b, w_c, expected, "prince", "princess", "monarch", "girl", "boy"]
        analogy_words = list(dict.fromkeys([w.strip().lower() for w in analogy_words if w.strip()]))

        # Compute vectors
        v_dict = {w: get_token_vector(w, tokenizer, wte_matrix) for w in analogy_words}
        v_a = v_dict[w_a]
        v_b = v_dict[w_b]
        v_c = v_dict[w_c]

        # Target vector arithmetic
        v_target = v_a - v_b + v_c

        # Compute cosine similarity of v_target against candidate words
        sim_scores = {}
        for w, vec in v_dict.items():
            if w in [w_a, w_b, w_c]:
                continue  # Skip input words
            sim = float(np.dot(v_target, vec) / (np.linalg.norm(v_target) * np.linalg.norm(vec)))
            sim_scores[w] = sim

        top_candidates = sorted(sim_scores.items(), key=lambda x: x[1], reverse=True)

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.markdown("**Top Predicted Neighbors:**")
            for rank, (cand, score) in enumerate(top_candidates[:5]):
                st.write(f"**#{rank+1}** `{cand}` — Cosine Sim: `{score:.4f}`")

        # Reduce to 3D for visualization
        all_vecs = np.array([v_dict[w] for w in analogy_words])
        an_coords_3d = reduce_to_3d(all_vecs, method="PCA", random_state=42)
        coord_map = {w: an_coords_3d[i] for i, w in enumerate(analogy_words)}

        with res_col2:
            # Pairs to draw lines between
            pairs = [(w_b, w_a), (w_c, expected)]
            fig_analogy = plot_3d_analogy(
                coords_dict=coord_map,
                analogy_pairs=pairs,
                title=f"Parallel Transformation Arrows: ({w_b}➔{w_a}) and ({w_c}➔{expected})"
            )
            st.plotly_chart(fig_analogy, use_container_width=True)

    # =========================================================================
    # TAB 3: Cosine Similarity Heatmap & Nearest Neighbors
    # =========================================================================
    with tab_similarity:
        st.subheader("Cosine Similarity Matrix & Nearest Neighbor Search")

        test_pool = [
            "dog", "cat", "wolf", "paris", "france", "berlin", 
            "germany", "computer", "algorithm", "king", "queen"
        ]
        pool_words = st.multiselect(
            "Select words for similarity matrix:",
            options=test_pool,
            default=test_pool[:8]
        )

        if len(pool_words) >= 2:
            pool_vecs = np.array([get_token_vector(w, tokenizer, wte_matrix) for w in pool_words])
            norms = np.linalg.norm(pool_vecs, axis=1, keepdims=True)
            norm_vecs = pool_vecs / norms
            cos_matrix = np.dot(norm_vecs, norm_vecs.T)

            fig_sim = px.imshow(
                cos_matrix,
                x=pool_words,
                y=pool_words,
                color_continuous_scale="RdBu_r",
                zmin=-0.2,
                zmax=1.0,
                text_auto=".2f",
                title="Pairwise Cosine Similarity Heatmap"
            )
            fig_sim.update_layout(height=420)
            st.plotly_chart(fig_sim, use_container_width=True)

    # ---------------------------------------------------------
    # Teacher's Corner & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Dimensionality Reduction & Vector Geometry (Viva Notes)"):
        st.markdown(
            """
            ### 1. PCA vs t-SNE vs UMAP
            | Method | Type | Best For | Viva Key Concept |
            | :--- | :--- | :--- | :--- |
            | **PCA** | Linear Orthogonal | Fast global variance preservation | Deterministic, finds directions of maximum variance via Singular Value Decomposition (SVD). |
            | **t-SNE** | Non-Linear Manifold | Separating distinct, tight local clusters | Minimizes Kullback-Leibler (KL) divergence between high-dim and low-dim Gaussian probabilities. Perplexity controls neighborhood scale. |
            | **UMAP** | Non-Linear Topological | Preserving both local clusters and global trajectory | Based on Riemannian geometry and algebraic topology. Much faster than t-SNE and preserves relative cluster distances better. |

            ---

            ### 2. Why does $v_{\\text{king}} - v_{\\text{man}} + v_{\\text{woman}} \\approx v_{\\text{queen}}$ work?
            - Neural language models optimize word vectors so that dot products reflect probability of co-occurrence.
            - Relational concepts like gender ($\vec{v}_{\\text{male}} \\to \\vec{v}_{\\text{female}}$) or capital cities ($\vec{v}_{\\text{country}} \\to \\vec{v}_{\\text{capital}}$) form roughly parallel linear translation vectors across different word pairs.
            - Adding and subtracting vectors shifts the coordinates along that specific conceptual axis!
            """
        )
