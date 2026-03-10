from __future__ import annotations

import math
from collections import Counter

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None


class EmbeddingModel:
    """Sentence embedding wrapper with a lightweight fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model = None
        if SentenceTransformer is not None:
            try:
                self._model = SentenceTransformer(model_name)
            except Exception:
                self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=float)
        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vectors, dtype=float)
        return np.asarray([self._fallback_embed(t) for t in texts], dtype=float)

    def _fallback_embed(self, text: str) -> np.ndarray:
        tokens = [t for t in (text or "").lower().split() if t]
        counts = Counter(tokens)
        dim = 256
        vec = np.zeros(dim, dtype=float)
        for token, count in counts.items():
            idx = hash(token) % dim
            vec[idx] += float(count)
        norm = math.sqrt(float(np.dot(vec, vec)))
        if norm > 0:
            vec = vec / norm
        return vec
