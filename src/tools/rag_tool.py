from __future__ import annotations

from src.rag.retriever import get_retriever
from src.tools.base import BaseTool, ToolResult


class RAGTool(BaseTool):
    name = "rag"

    async def run(self, payload: dict) -> ToolResult:
        query = payload.get("message", "")
        top_k = int(payload.get("top_k", 4))
        docs = get_retriever().retrieve(query, top_k=top_k)
        return ToolResult(name=self.name, success=True, output={"documents": docs})
