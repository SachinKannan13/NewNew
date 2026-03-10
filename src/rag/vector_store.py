from __future__ import annotations

import numpy as np


class VectorStore:
    """Simple in-memory vector store with cosine similarity search."""

    def __init__(self):
        self._docs: list[dict] = []
        self._vectors: np.ndarray | None = None

    def add(self, docs: list[dict], vectors: np.ndarray) -> None:
        if len(docs) == 0:
            return
        self._docs.extend(docs)
        if self._vectors is None or self._vectors.size == 0:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[dict]:
        if self._vectors is None or self._vectors.size == 0:
            return []
        q = query_vector.reshape(1, -1)
        scores = (self._vectors @ q.T).reshape(-1)
        order = np.argsort(scores)[::-1][: max(top_k, 1)]
        results = []
        for i in order:
            doc = dict(self._docs[int(i)])
            doc["score"] = float(scores[int(i)])
            results.append(doc)
        return results
