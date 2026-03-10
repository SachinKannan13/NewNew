from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    name: str
    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BaseTool:
    name: str = "base"

    async def run(self, payload: dict[str, Any]) -> ToolResult:
        raise NotImplementedError
