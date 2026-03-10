import functools

from src.config.settings import get_settings
from src.rag.document_loader import load_documents
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore


class Retriever:
    def __init__(self):
        settings = get_settings()
        self._embedder = EmbeddingModel()
        self._store = VectorStore()
        docs = load_documents(settings.rag_docs_path)
        if docs:
            vectors = self._embedder.encode([d["text"] for d in docs])
            self._store.add(docs, vectors)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        qvec = self._embedder.encode([query])
        return self._store.search(qvec[0], top_k=top_k)


@functools.cache
def get_retriever() -> Retriever:
    return Retriever()
