"""
3D Plotting Helper using Plotly
Provides interactive, rotatable 3D visualizations for:
- Token and sentence embedding point clouds with cluster colors
- Word analogy vector arithmetic arrows (king - man + woman = queen)
- 3D Sinusoidal Positional Encoding wave surfaces
- 3D Multi-head Attention landscapes (Query x Key x Weight)
- 3D Semantic Retrieval space (document chunks + query + match vectors)
"""

import numpy as np
import plotly.graph_objects as go
from typing import List, Optional, Tuple, Dict, Any


def plot_3d_embeddings(
    coords_3d: np.ndarray,
    labels: List[str],
    categories: Optional[List[str]] = None,
    title: str = "3D Semantic Embedding Space",
    color_discrete_map: Optional[Dict[str, str]] = None
) -> go.Figure:
    """
    Renders an interactive rotatable 3D scatter plot of word/token embeddings.
    """
    fig = go.Figure()

    if categories is None:
        categories = ["Default"] * len(labels)

    unique_categories = list(dict.fromkeys(categories))
    
    # Palette of distinctive colors for categories
    palette = [
        "#3B82F6", "#EF4444", "#10B981", "#F59E0B", 
        "#8B5CF6", "#EC4899", "#14B8A6", "#F97316"
    ]

    for cat_idx, cat in enumerate(unique_categories):
        mask = [c == cat for c in categories]
        cat_coords = coords_3d[mask]
        cat_labels = [labels[i] for i, m in enumerate(mask) if m]

        color = (
            color_discrete_map.get(cat, palette[cat_idx % len(palette)]) 
            if color_discrete_map else palette[cat_idx % len(palette)]
        )

        fig.add_trace(go.Scatter3d(
            x=cat_coords[:, 0],
            y=cat_coords[:, 1],
            z=cat_coords[:, 2],
            mode="markers+text",
            text=cat_labels,
            textposition="top center",
            textfont=dict(size=12, color="#0F172A", family="sans-serif"),
            hoverinfo="text",
            hovertext=[f"<b>{l}</b><br>Category: {cat}<br>X: {x:.2f}, Y: {y:.2f}, Z: {z:.2f}" 
                       for l, (x, y, z) in zip(cat_labels, cat_coords)],
            name=cat,
            marker=dict(
                size=8,
                color=color,
                opacity=0.9,
                line=dict(color="#FFFFFF", width=1.5)
            )
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, family="sans-serif", color="#0F172A")),
        scene=dict(
            xaxis=dict(title="Dim 1", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="Dim 2", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Dim 3", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=580
    )
    return fig


def plot_3d_analogy(
    coords_dict: Dict[str, np.ndarray],
    analogy_pairs: List[Tuple[str, str]],
    title: str = "Word Analogy: Vector Arithmetic in 3D (v_king - v_man + v_woman ≈ v_queen)"
) -> go.Figure:
    """
    Renders 3D scatter points and directional 3D vector lines connecting analogy word pairs.
    Example: pair=('man', 'king') and pair=('woman', 'queen') to show parallel transformation vectors.
    """
    fig = go.Figure()

    # Plot word points
    words = list(coords_dict.keys())
    pts = np.array([coords_dict[w] for w in words])

    fig.add_trace(go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers+text",
        text=words,
        textposition="top center",
        textfont=dict(size=14, color="#1E293B", family="sans-serif"),
        marker=dict(size=10, color="#2563EB", line=dict(color="#FFFFFF", width=2)),
        name="Concepts"
    ))

    # Add 3D lines and arrows for relationships
    colors = ["#DC2626", "#16A34A", "#9333EA", "#EA580C"]
    for idx, (w_from, w_to) in enumerate(analogy_pairs):
        if w_from in coords_dict and w_to in coords_dict:
            p1 = coords_dict[w_from]
            p2 = coords_dict[w_to]
            c = colors[idx % len(colors)]

            # Vector line
            fig.add_trace(go.Scatter3d(
                x=[p1[0], p2[0]],
                y=[p1[1], p2[1]],
                z=[p1[2], p2[2]],
                mode="lines",
                line=dict(color=c, width=6, dash="solid"),
                name=f"{w_from} ➔ {w_to}",
                hoverinfo="text",
                hovertext=f"Transformation: {w_from} ➔ {w_to}"
            ))

            # Arrowhead represented as a slightly larger marker at destination
            fig.add_trace(go.Scatter3d(
                x=[p2[0]],
                y=[p2[1]],
                z=[p2[2]],
                mode="markers",
                marker=dict(size=8, color=c, symbol="diamond"),
                showlegend=False,
                hoverinfo="skip"
            ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        scene=dict(
            xaxis=dict(title="Dim 1", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="Dim 2", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Dim 3", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=550
    )
    return fig


def plot_positional_encoding_3d(pe_matrix: np.ndarray, max_len: int = 50, d_model: int = 64) -> go.Figure:
    """
    Renders an interactive 3D Surface plot of the Sinusoidal Positional Encoding matrix.
    X-axis: Embedding Dimension (2i, 2i+1)
    Y-axis: Sequence Position (0, 1, 2, ...)
    Z-axis: Sinusoidal amplitude (-1.0 to +1.0)
    """
    # Slice for visualization
    pe_slice = pe_matrix[:max_len, :d_model]

    fig = go.Figure(data=[go.Surface(
        z=pe_slice,
        colorscale="Viridis",
        colorbar=dict(title="Amplitude"),
        contours=dict(
            z=dict(show=True, usecolormap=True, project_z=True)
        )
    )])

    fig.update_layout(
        title=dict(text="3D Sinusoidal Positional Encoding Wave Surface (Vaswani et al. 2017)", font=dict(size=16)),
        scene=dict(
            xaxis=dict(title="Dimension index (i)", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="Token Position (pos)", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Amplitude sin/cos", range=[-1.1, 1.1], backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=560
    )
    return fig


def plot_attention_3d(attention_weights: np.ndarray, tokens: List[str], title: str = "3D Self-Attention Landscape") -> go.Figure:
    """
    Renders 3D attention surface plot:
    X: Query Token
    Y: Key Token
    Z: Attention Weight (0.0 to 1.0)
    """
    n_tokens = len(tokens)
    x_indices = list(range(n_tokens))
    y_indices = list(range(n_tokens))

    fig = go.Figure(data=[go.Surface(
        z=attention_weights,
        x=x_indices,
        y=y_indices,
        colorscale="Magma",
        colorbar=dict(title="Attention Weight")
    )])

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        scene=dict(
            xaxis=dict(
                title="Query Token (Row)",
                tickmode="array",
                tickvals=x_indices,
                ticktext=tokens,
                backgroundcolor="#F8FAFC",
                gridcolor="#E2E8F0"
            ),
            yaxis=dict(
                title="Key Token (Col)",
                tickmode="array",
                tickvals=y_indices,
                ticktext=tokens,
                backgroundcolor="#F8FAFC",
                gridcolor="#E2E8F0"
            ),
            zaxis=dict(title="Weight (Softmax)", range=[0.0, 1.0], backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=580
    )
    return fig


def plot_retrieval_3d(
    doc_coords: np.ndarray,
    doc_texts: List[str],
    query_coord: np.ndarray,
    query_text: str,
    top_k_indices: List[int],
    similarity_scores: List[float]
) -> go.Figure:
    """
    Renders a 3D RAG retrieval space showing:
    - Corpus document chunks in blue
    - Top-k retrieved chunks in emerald green
    - User Query in bright red
    - 3D connection lines from query to the top-k retrieved chunks with similarity scores
    """
    fig = go.Figure()

    # 1. Corpus chunks (unretrieved)
    unretrieved_mask = [i not in top_k_indices for i in range(len(doc_texts))]
    if any(unretrieved_mask):
        un_coords = doc_coords[unretrieved_mask]
        un_texts = [doc_texts[i] for i, m in enumerate(unretrieved_mask) if m]
        fig.add_trace(go.Scatter3d(
            x=un_coords[:, 0],
            y=un_coords[:, 1],
            z=un_coords[:, 2],
            mode="markers",
            marker=dict(size=6, color="#94A3B8", opacity=0.7),
            name="Corpus Documents",
            hoverinfo="text",
            hovertext=[f"<b>Doc:</b> {t[:80]}..." for t in un_texts]
        ))

    # 2. Top-k retrieved chunks
    top_coords = doc_coords[top_k_indices]
    top_texts = [doc_texts[i] for i in top_k_indices]
    fig.add_trace(go.Scatter3d(
        x=top_coords[:, 0],
        y=top_coords[:, 1],
        z=top_coords[:, 2],
        mode="markers+text",
        text=[f"Rank #{rank+1}" for rank in range(len(top_k_indices))],
        textposition="top center",
        marker=dict(size=11, color="#10B981", symbol="circle", line=dict(color="#FFFFFF", width=2)),
        name="Top-K Retrieved",
        hoverinfo="text",
        hovertext=[f"<b>Rank #{r+1} (Sim: {s:.3f})</b><br>{t}" for r, (s, t) in enumerate(zip(similarity_scores, top_texts))]
    ))

    # 3. Query point
    fig.add_trace(go.Scatter3d(
        x=[query_coord[0]],
        y=[query_coord[1]],
        z=[query_coord[2]],
        mode="markers+text",
        text=["Query"],
        textposition="bottom center",
        marker=dict(size=14, color="#EF4444", symbol="diamond", line=dict(color="#FFFFFF", width=2)),
        name="User Query",
        hoverinfo="text",
        hovertext=f"<b>Query:</b> {query_text}"
    ))

    # 4. Connection lines from Query to Top-k
    for r, (idx, score) in enumerate(zip(top_k_indices, similarity_scores)):
        chunk_c = doc_coords[idx]
        fig.add_trace(go.Scatter3d(
            x=[query_coord[0], chunk_c[0]],
            y=[query_coord[1], chunk_c[1]],
            z=[query_coord[2], chunk_c[2]],
            mode="lines",
            line=dict(color="#10B981", width=5, dash="dash"),
            name=f"Rank #{r+1} link (cos={score:.2f})",
            hoverinfo="text",
            hovertext=f"Retrieval Link Rank #{r+1} | Cosine: {score:.3f}"
        ))

    fig.update_layout(
        title=dict(text="3D Vector Retrieval Space: Query vs Document Chunks", font=dict(size=16)),
        scene=dict(
            xaxis=dict(title="Dim 1", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            yaxis=dict(title="Dim 2", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
            zaxis=dict(title="Dim 3", backgroundcolor="#F8FAFC", gridcolor="#E2E8F0"),
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=580
    )
    return fig
