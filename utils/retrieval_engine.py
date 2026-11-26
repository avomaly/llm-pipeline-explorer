"""
Retrieval Engine (Vector Store)
Pure NumPy & scikit-learn cosine similarity backend for semantic retrieval.
Modular design: all search queries run through a clean function so you can
seamlessly drop in faiss-cpu or ChromaDB whenever you wish.
"""

import numpy as np
from typing import List, Dict, Any, Tuple


class VectorStore:
    """
    Lightweight, portable in-memory vector database.
    Computes cosine similarity: cos_sim(u, v) = (u . v) / (||u|| * ||v||)
    """

    def __init__(self):
        self.documents: List[str] = []
        self.embeddings: np.ndarray = np.empty((0, 0))

    def add_documents(self, docs: List[str], embeddings: np.ndarray) -> None:
        """
        Stores document chunks and their normalized embedding vectors.
        
        Parameters:
            docs: List of text strings (chunks)
            embeddings: np.ndarray of shape (N, D)
        """
        self.documents = list(docs)
        # Normalize embeddings to unit norm for fast cosine distance via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # Prevent division by zero
        self.embeddings = embeddings / norms

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Performs cosine similarity search against stored document embeddings.
        
        NOTE FOR VIVA:
        Since both query and document vectors are L2-normalized, the cosine similarity
        is simply the dot product: cos(q, d) = q @ d.
        
        To swap in faiss-cpu later:
            import faiss
            index = faiss.IndexFlatIP(dimension) # Inner Product on normalized vectors
            index.add(self.embeddings.astype('float32'))
            scores, indices = index.search(query_vector.astype('float32'), top_k)
        """
        if len(self.documents) == 0 or self.embeddings.shape[0] == 0:
            return []

        # Ensure query is 1D vector and L2-normalized
        q = query_vector.flatten()
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        # Compute dot product against all document vectors
        similarities = np.dot(self.embeddings, q)

        # Retrieve top-k indices sorted in descending order
        top_k = min(top_k, len(self.documents))
        sorted_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in sorted_indices:
            results.append({
                "index": int(idx),
                "text": self.documents[idx],
                "score": float(similarities[idx])
            })

        return results
