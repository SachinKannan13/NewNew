from __future__ import annotations

import math
from collections import Counter, deque


class ConversationMemory:
    def __init__(self, max_recent: int = 8):
        self._recent = deque(maxlen=max_recent)
        self._long_term: list[dict] = []

    def store_message(self, role: str, content: str, metadata: dict | None = None) -> None:
        item = {
            "role": role,
            "content": content,
            "metadata": metadata or {},
        }
        self._recent.append(item)
        self._long_term.append(
            {
                "role": role,
                "content": content,
                "metadata": metadata or {},
                "vector": self._embed(content),
            }
        )

    def retrieve_context(self, query: str, top_k: int = 3) -> dict:
        qvec = self._embed(query)
        scored = []
        for item in self._long_term:
            score = self._cosine(qvec, item.get("vector", {}))
            scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        long_items = [
            {"role": it["role"], "content": it["content"], "metadata": it["metadata"]}
            for _, it in scored[: max(top_k, 0)]
        ]
        return {
            "short_term_memory": list(self._recent),
            "long_term_memory": long_items,
        }

    @staticmethod
    def _embed(text: str) -> dict[str, float]:
        tokens = [t for t in (text or "").lower().split() if t]
        counts = Counter(tokens)
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        return {k: float(v) / norm for k, v in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a).intersection(b)
        return sum(a[k] * b[k] for k in common)


_memory_registry: dict[str, ConversationMemory] = {}


def get_conversation_memory(session_id: str) -> ConversationMemory:
    if session_id not in _memory_registry:
        _memory_registry[session_id] = ConversationMemory()
    return _memory_registry[session_id]
