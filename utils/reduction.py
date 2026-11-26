"""
Dimensionality Reduction Helper
Reduces high-dimensional embeddings (e.g. 768 or 384 dimensions) down to 3D
using PCA, t-SNE, or UMAP for interactive Plotly visualizations.
"""

import numpy as np
from typing import Tuple


def reduce_to_3d(
    vectors: np.ndarray,
    method: str = "PCA",
    perplexity: int = 5,
    n_neighbors: int = 5,
    random_state: int = 42
) -> np.ndarray:
    """
    Reduces an (N, D) matrix of embedding vectors to (N, 3).
    
    Parameters:
        vectors: np.ndarray of shape (N, D)
        method: 'PCA', 't-SNE', or 'UMAP'
        perplexity: t-SNE perplexity parameter (auto-adjusted if sample size is small)
        n_neighbors: UMAP neighborhood size
        random_state: Seed for reproducibility
        
    Returns:
        np.ndarray of shape (N, 3)
    """
    n_samples, n_features = vectors.shape

    # Edge cases: fewer than 3 samples
    if n_samples == 0:
        return np.zeros((0, 3))
    if n_samples == 1:
        return np.zeros((1, 3))
    if n_samples == 2:
        return np.column_stack([vectors[:, :2], np.zeros((2, 1))])

    method = method.upper()

    if method == "PCA":
        from sklearn.decomposition import PCA
        n_components = min(3, n_samples, n_features)
        pca = PCA(n_components=n_components, random_state=random_state)
        reduced = pca.fit_transform(vectors)
        # Pad with zeros if fewer than 3 components could be extracted
        if reduced.shape[1] < 3:
            pad = np.zeros((n_samples, 3 - reduced.shape[1]))
            reduced = np.hstack([reduced, pad])
        return reduced

    elif method == "T-SNE":
        from sklearn.manifold import TSNE
        # Perplexity must be less than n_samples
        safe_perplexity = max(1, min(perplexity, n_samples - 1))
        tsne = TSNE(
            n_components=3,
            perplexity=safe_perplexity,
            random_state=random_state,
            init="random",
            learning_rate="auto"
        )
        return tsne.fit_transform(vectors)

    elif method == "UMAP":
        try:
            import umap
            safe_neighbors = max(2, min(n_neighbors, n_samples - 1))
            reducer = umap.UMAP(
                n_components=3,
                n_neighbors=safe_neighbors,
                random_state=random_state
            )
            return reducer.fit_transform(vectors)
        except Exception:
            # Fallback to PCA if UMAP raises an error or is missing
            from sklearn.decomposition import PCA
            pca = PCA(n_components=min(3, n_samples), random_state=random_state)
            return pca.fit_transform(vectors)

    else:
        raise ValueError(f"Unknown reduction method '{method}'. Choose 'PCA', 't-SNE', or 'UMAP'.")
