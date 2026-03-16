"""
Query Preprocessor — runs before classification and SQL generation.

Single combined step:
  preprocess_query() — Fix typos AND resolve follow-ups in one LLM call.

Legacy wrappers correct_query() and resolve_followup() are kept for
backward compatibility but delegate to preprocess_query().
"""
from __future__ import annotations

import re
from typing import Optional

from src.utils.llm_client import get_llm_client
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Combined preprocessor (single LLM call) ──────────────────────────────────

_PREPROCESS_SYSTEM = (
    "You are a query preprocessing assistant for a business analytics chatbot. "
    "You have TWO jobs in ONE pass:\n\n"
    "1. FIX TYPOS: Fix spelling, grammar, and typos while keeping the original intent.\n"
    "2. RESOLVE FOLLOW-UPS: If the question references prior conversation "
    "(pronouns like 'they', 'those', 'it', or phrases like 'what about', 'instead'), "
    "rewrite it as a fully self-contained standalone question using the conversation history.\n\n"
    "Rules:\n"
    "- Do NOT answer the question.\n"
    "- Do NOT add analytical interpretation.\n"
    "- Keep domain terms (department, grade, score, etc.) exactly as used.\n"
    "- Return ONLY the final corrected/resolved question as plain text.\n"
    "- If the question is already correct and standalone, return it unchanged."
)


async def preprocess_query(
    message: str,
    successful_history: list[dict],
) -> tuple[str, bool]:
    """
    Single LLM call that fixes typos AND resolves follow-ups.
    Returns (processed_message, was_changed).
    """
    if len(message.strip()) < 6 and not successful_history:
        return message, False

    try:
        llm = get_llm_client()

        prompt_parts = []
        if successful_history:
            history_text = _format_history(successful_history[-5:])
            prompt_parts.append(f"Conversation history:\n{history_text}\n")
        prompt_parts.append(f"New user question: {message}")

        result = await llm.complete(
            system=_PREPROCESS_SYSTEM,
            messages=[{"role": "user", "content": "\n".join(prompt_parts)}],
            max_tokens=300,
            temperature=0.0,
        )
        result = result.strip()

        if not result or len(result) > len(message) * 4:
            return message, False

        was_changed = _meaningful_change(message, result)
        if was_changed:
            logger.info("query_preprocessed", original=message, result=result)
        return result, was_changed

    except Exception as e:
        logger.warning("preprocess_query_failed", error=str(e))
        return message, False


def _meaningful_change(original: str, corrected: str) -> bool:
    """Return True only if the correction changed something beyond casing/spaces."""
    a = re.sub(r"\s+", " ", original.strip().lower())
    b = re.sub(r"\s+", " ", corrected.strip().lower())
    return a != b


# ── Legacy wrappers (backward compat) ────────────────────────────────────────

async def correct_query(message: str) -> tuple[str, bool]:
    """Legacy wrapper — delegates to preprocess_query with no history."""
    return await preprocess_query(message, [])


async def resolve_followup(
    message: str,
    successful_history: list[dict],
) -> tuple[str, bool]:
    """Legacy wrapper — delegates to preprocess_query."""
    return await preprocess_query(message, successful_history)


def _format_history(history: list[dict]) -> str:
    lines = []
    for i, turn in enumerate(history, 1):
        q = turn.get("question", "")
        a = turn.get("answer", "")[:300]
        lines.append(f"Turn {i}:")
        lines.append(f"  User: {q}")
        lines.append(f"  Assistant: {a}")
    return "\n".join(lines)