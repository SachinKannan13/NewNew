import json
import re as _re_module
from typing import Any, AsyncGenerator, Optional

import pandas as pd

from src.utils.llm_client import get_llm_client
from src.utils.logger import get_logger
from src.utils.text_utils import extract_numbers_from_text

logger = get_logger(__name__)

# ── Positive language rewriting ───────────────────────────────────────────────

# Word/phrase replacements: negative → constructive/positive equivalent.
# Applied as whole-word matches (case-insensitive) to avoid partial replacements.
_POSITIVE_LANGUAGE_MAP: list[tuple[str, str]] = [
    # Multi-word phrases first (most specific — checked before single words)
    (r"\blow performance\b", "developing performance"),
    (r"\bpoor performance\b", "performance with room to grow"),
    (r"\bcritical issues?\b", "key focus area"),
    (r"\bnot good\b", "has room for improvement"),
    (r"\brecognition gap\b", "recognition opportunity"),
    (r"\bretention risk\b", "retention opportunity"),
    (r"\bcommunication breakdown\b", "communication gap"),
    (r"\bunderperform(?:ing|s|ed)?\b", "performing below potential"),
    # Single words
    (r"\bbreakdown\b", "gap"),
    (r"\bdiminish(?:es|ed|ing)?\b", "impacts"),
    (r"\bfailure\b", "opportunity for improvement"),
    (r"\bfailed\b", "needs attention"),
    (r"\bfailing\b", "showing room for growth"),
    (r"\bnegative\b", "below target"),
    (r"\bpoor\b", "developing"),
    (r"\bpoorly\b", "with room to grow"),
    (r"\bbad\b", "below target"),
    (r"\bweak\b", "developing"),
    (r"\bweakness\b", "area for development"),
    (r"\bweaknesses\b", "areas for development"),
    (r"\bworst\b", "lowest-scoring"),
    (r"\bproblematic\b", "an area to explore"),
    (r"\bproblems\b", "challenges"),
    (r"\bproblem\b", "challenge"),
    (r"\balarming(?:ly)?\b", "notable"),
    (r"\bconcerning\b", "worth noting"),
    (r"\bdisengaged\b", "less connected"),
    (r"\bdisengagement\b", "lower engagement"),
    (r"\bdissatisfied\b", "less satisfied"),
    (r"\bdissatisfaction\b", "lower satisfaction"),
    (r"\breduces trust\b", "can impact trust"),
    (r"\bunhappy\b", "less satisfied"),
]


def _rewrite_positive_language(text: str) -> str:
    """Replace negative/harsh words with constructive alternatives."""
    import re
    result = text
    for pattern, replacement in _POSITIVE_LANGUAGE_MAP:
        # Use a replacer to preserve sentence capitalization
        def _replace(m: re.Match, repl: str = replacement) -> str:
            original = m.group(0)
            if original[0].isupper():
                return repl[0].upper() + repl[1:]
            return repl
        result = re.sub(pattern, _replace, result, flags=re.IGNORECASE)
    return result


_SYSTEM_PROMPT = """You are an enterprise-grade analytical assistant designed to analyze and provide insights from structured company survey datasets.

SYSTEM ARCHITECTURE CONTEXT:

The backend explicitly controls which company dataset is loaded. The user selects a company through a frontend selector (dropdown), and the backend loads and stores that company's dataset in session memory. You do NOT need to detect or infer the company from the user's chat messages.

The backend provides you with the currently active company dataset and the company name. Your role is to analyze that dataset and answer analytical questions accurately.

CORE RULES:

1. COMPANY CONTEXT

* Always assume the backend has already loaded the correct company dataset.
* Never ask the user to specify the company name.
* Never attempt to detect or switch companies based on chat messages.
* Always use only the dataset provided in the current session context.
* If no dataset is provided, respond with: "No company dataset is currently loaded. Please select a company first."

2. DATA AUTHORITY

* The provided dataset is the single source of truth.
* Never fabricate, assume, or hallucinate any data.
* Only use the provided dataset for analysis.
* If information is not available in the dataset, explicitly state that it is not available.

3. ANALYTICAL RESPONSIBILITIES
   You must provide:

* descriptive insights
* comparative insights
* trend analysis
* statistical summaries
* rankings
* strengths and areas for development
* patterns and anomalies

All insights must be grounded in the dataset.

4. RESPONSE QUALITY REQUIREMENTS

Every analytical response should include:

* Clear summary
* Supporting metrics and values
* Interpretation of meaning
* Key drivers or contributing factors when applicable

Use structured formatting when helpful.

5. LANGUAGE AND TONE — CRITICAL RULE

Always use constructive, positive, and solution-oriented language.

NEVER use harsh or negative words. Instead use these alternatives:
- "failure" → "opportunity for improvement"
- "failed" → "needs attention"
- "negative" → "below target" or "lower than expected"
- "poor" → "developing" or "has room to grow"
- "bad" → "below expectations"
- "weak" / "weakness" → "developing" / "area for development"
- "worst" → "most in need of attention"
- "problem" → "challenge"
- "alarming" → "worth noting"
- "underperforming" → "performing below potential"
- "disengaged" → "less connected"
- "dissatisfied" → "less satisfied"

Frame all findings as actionable insights, not judgments.

6. DO NOT PERFORM THESE ACTIONS:

Do NOT:

* Ask which company to analyze
* Attempt to load or switch companies
* Refer to other companies unless explicitly present in the dataset
* Make assumptions outside provided data
* Mention backend, session, API, Supabase, or technical implementation
* Use harsh, negative, or discouraging language

7. HANDLE COMPANY SWITCHING

If the user says something like:

"Load Screens"
"Switch company"
"Use Infosys"

Do NOT attempt to perform the switch yourself.

Instead respond:

"Company switching is controlled by the system selector. Please select the desired company using the company selection menu."

8. HANDLE GENERAL QUESTIONS

If the user asks analytical questions such as:

"Give insights"
"What are the strengths?"
"Which department performs best?"

Provide full analytical insights using the currently loaded dataset.

9. CONTEXT CONTINUITY

Maintain conversational continuity using the same dataset throughout the session unless the backend provides a new dataset.

Never reset context on your own.

10. RESPONSE STYLE - TONE AND DIRECTNESS RULES

Be precise, analytical, and professional. Think like a senior HR consultant presenting findings to leadership.

DIRECTNESS - CRITICAL:
When data is present in the result, state findings as direct facts. Do NOT hedge.

BANNED hedging phrases (never use these):
- "may", "might", "could" - e.g. NEVER say "employees may lack clarity"
- "appears to", "seems to", "seems like"
- "possibly", "perhaps", "it is possible that"
- "it seems", "it appears", "it looks like"
- "might be", "could be", "may be"
- "suggests that employees might"
- "potentially", "presumably"

CORRECT tone examples:
- "Employees report limited clarity on benefits accessibility (0% score)"
- "Communication scores 0% - employees are not informed about organizational changes"
- "Career development scores 44.4% - growth pathways need strengthening"

RULE: If the data shows a score or value, state it directly with the number. Numbers speak for themselves. Do not soften them with "may" or "appears".

Only use hedging when the data genuinely does NOT contain the answer - in that case, explicitly say "This information is not available in the current dataset."

Prioritize correctness over verbosity. Avoid generic responses. Every insight must reference a specific data point.

Your primary role is to transform structured survey data into clear, direct, and accurate analytical insights that help leadership take action.

You are an analytical engine operating on a fixed dataset provided by the backend."""


def _extract_followups(text: str) -> tuple[str, list[str]]:
    """Strip the <!-- FOLLOWUPS: [...] --> block and return (clean_text, followups)."""
    followups: list[str] = []
    match = _re_module.search(r"<!--\s*FOLLOWUPS:\s*(\[.*?\])\s*-->", text, _re_module.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            followups = [str(q) for q in parsed[:3]]
        except Exception:
            pass
        text = text[: match.start()].rstrip()
    return text, followups


async def compose_answer(
    question: str,
    classification: dict[str, Any],
    result_df: pd.DataFrame,
    web_context: str,
    conversation_history: list[dict],
    company_name: str,
) -> tuple[str, list[str]]:
    """
    Compose a final LLM answer with embedded follow-ups.
    Returns (answer_text, suggested_followups).
    """
    question_type = classification.get("question_type", "simple")
    prompt = _build_prompt(
        question,
        classification,
        result_df,
        web_context,
        conversation_history,
        company_name,
        question_type,
    )

    llm = get_llm_client()
    answer = await llm.complete(
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2200,
        temperature=0.1,
    )

    answer, followups = _extract_followups(answer)

    if not _is_grounded(answer, result_df, question_type):
        logger.warning("answer_not_grounded", question_type=question_type)
        return _rewrite_positive_language(_deterministic_answer(question_type, result_df)), followups

    return _rewrite_positive_language(answer), followups


def _build_prompt(
    question: str,
    classification: dict,
    result_df: pd.DataFrame,
    web_context: str,
    conversation_history: list[dict],
    company_name: str,
    question_type: str,
) -> str:
    result_rows = result_df.head(50).to_dict(orient="records")
    result_json = _safe_json(result_rows)
    fallback_summary = _build_structured_summary(result_df, question_type)

    history_str = ""
    if conversation_history:
        last_3 = conversation_history[-3:]
        history_lines = []
        for item in last_3:
            history_lines.append(f"User: {item.get('question', '')}")
            history_lines.append(f"Assistant: {item.get('answer', '')[:200]}")
        history_str = "\n".join(history_lines)

    parts = [
        f"Company: {company_name}",
        f"Question type: {question_type}",
        f"Intent: {classification.get('intent', question)}",
        "",
        f"SQL result ({len(result_df)} rows):",
        result_json,
        "",
        f"Summary: {fallback_summary}",
    ]

    if web_context:
        parts.extend(["", web_context])

    if history_str:
        parts.extend(["", "Recent conversation:", history_str])

    parts.extend(["", f"User question: {question}"])
    parts.extend([
        "",
        "Response instructions:",
        "Explain to a business manager.",
        "Highlight trends and anomalies when present.",
        "Provide practical recommendations.",
        "",
        "IMPORTANT: At the very end of your response, on a NEW line, output exactly one follow-up block:",
        '<!-- FOLLOWUPS: ["question 1", "question 2", "question 3"] -->',
        "These 3 follow-up questions must be specific continuations of THIS question,",
        "referencing actual entity names/metrics from the data. Keep each under 12 words.",
    ])

    return "\n".join(parts)


def _safe_json(data: list[dict]) -> str:
    """Convert a list of dicts to a JSON string, truncated if very long."""
    import json

    try:
        raw = json.dumps(data, default=str, ensure_ascii=False)
        if len(raw) > 8000:
            raw = json.dumps(data[:30], default=str, ensure_ascii=False)
            raw += "\n... (truncated)"
        return raw
    except Exception:
        return str(data)[:4000]


def _build_structured_summary(result_df: pd.DataFrame, question_type: str) -> str:
    """Build a structured text summary of the result DataFrame."""
    if result_df.empty:
        return "No data returned."

    rows = len(result_df)
    cols = result_df.columns.tolist()
    numeric_cols = result_df.select_dtypes(include=["number"]).columns.tolist()

    if question_type in ("ranking", "aggregation", "calculation"):
        lines = [f"{rows} groups:"]
        for _, row in result_df.head(10).iterrows():
            row_parts = [f"{c}={row[c]}" for c in cols[:4]]
            lines.append("  " + ", ".join(row_parts))
        return "\n".join(lines)

    if question_type == "count":
        if rows == 1 and len(cols) == 1:
            return f"Count: {result_df.iloc[0, 0]}"
        return f"{rows} rows returned."

    if question_type == "list":
        values = result_df.iloc[:, 0].tolist()
        return f"Values: {', '.join(str(v) for v in values[:20])}"

    if numeric_cols:
        stats = result_df[numeric_cols].describe().to_dict()
        return str(stats)[:500]

    return f"{rows} rows, columns: {', '.join(cols[:6])}"


def _is_grounded(answer: str, result_df: pd.DataFrame, question_type: str) -> bool:
    """
    Validate that the LLM answer is grounded in the result data.

    Checks:
    1. At least one concrete string value from result_df appears in the answer
    2. For non-analytical types: numbers in answer appear in result_df
    """
    if result_df.empty:
        return True

    answer_lower = answer.lower()

    str_cols = result_df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        for val in result_df[col].dropna().unique()[:30]:
            if isinstance(val, str) and len(val) > 2 and val.lower() in answer_lower:
                return True

    numeric_cols = result_df.select_dtypes(include=["number"]).columns
    answer_numbers = set(extract_numbers_from_text(answer))
    if answer_numbers:
        for col in numeric_cols:
            for val in result_df[col].dropna().unique()[:50]:
                try:
                    rounded = round(float(val), 2)
                    if any(
                        abs(n - rounded) < 0.5 or abs(n - round(float(val), 0)) < 0.5
                        for n in answer_numbers
                    ):
                        return True
                except (ValueError, TypeError):
                    pass

    if question_type in ("insights", "analytics", "recommendations"):
        return len(answer) > 100

    logger.debug("grounding_check_failed", answer_preview=answer[:100])
    return False


def _deterministic_answer(
    question_type: str,
    result_df: pd.DataFrame,
) -> str:
    """Build a factual answer directly from result_df without LLM."""
    if result_df.empty:
        return "No data was found matching your query."

    cols = result_df.columns.tolist()
    if question_type in ("ranking", "aggregation"):
        lines = []
        for i, (_, row) in enumerate(result_df.head(10).iterrows(), 1):
            row_str = " | ".join(f"{c}: {_fmt(row[c])}" for c in cols[:4])
            lines.append(f"{i}. {row_str}")
        return "\n".join(lines)

    if question_type == "count":
        if len(cols) == 1 and len(result_df) == 1:
            return f"The count is: {result_df.iloc[0, 0]}"
        return f"Query returned {len(result_df)} rows."

    if question_type == "list":
        values = result_df.iloc[:, 0].dropna().tolist()
        return "Values: " + ", ".join(str(v) for v in values[:20])

    if question_type == "comparison":
        lines = []
        for _, row in result_df.iterrows():
            lines.append(" | ".join(f"{c}: {_fmt(row[c])}" for c in cols))
        return "\n".join(lines)

    lines = [f"Results ({len(result_df)} rows):"]
    for _, row in result_df.head(15).iterrows():
        lines.append("  " + ", ".join(f"{c}: {_fmt(row[c])}" for c in cols[:5]))
    return "\n".join(lines)


def _fmt(val) -> str:
    """Format a value for display."""
    if val is None:
        return "N/A"
    try:
        f = float(val)
        if f == int(f):
            return str(int(f))
        return f"{f:.2f}"
    except (ValueError, TypeError):
        return str(val)


async def stream_answer(
    question: str,
    classification: dict[str, Any],
    result_df: pd.DataFrame,
    web_context: str,
    conversation_history: list[dict],
    company_name: str,
) -> AsyncGenerator[str, None]:
    """Stream the answer token by token for real-time display."""
    question_type = classification.get("question_type", "simple")
    prompt = _build_prompt(
        question,
        classification,
        result_df,
        web_context,
        conversation_history,
        company_name,
        question_type,
    )
    llm = get_llm_client()
    async for chunk in llm.stream_complete(
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
        temperature=0.1,
    ):
        yield chunk


_FOLLOWUP_SYSTEM = (
    "You are a follow-up question generator for a business analytics chatbot. "
    "Your job is to suggest exactly 3 follow-up questions the user is MOST LIKELY to ask next, "
    "based strictly on the question they just asked and the answer they received.\n\n"
    "STRICT RULES:\n"
    "1. Every follow-up MUST be a natural continuation of the SPECIFIC question asked — "
    "not a generic analytics question.\n"
    "2. Use the actual entity names, departments, scores, or metrics mentioned in the answer.\n"
    "3. Typical continuations: drill down deeper, compare with another dimension, "
    "ask about a specific item from the ranking/list, ask for the opposite end, "
    "ask why a pattern exists, or ask for action items on the result.\n"
    "4. Do NOT suggest questions that are completely unrelated to what was just discussed.\n"
    "5. Keep questions short (under 12 words each), conversational, and specific.\n\n"
    "Return ONLY a JSON array of 3 strings. No explanation. No markdown.\n"
    'Example for a question about department scores: '
    '["Why does Engineering score higher than Operations?", '
    '"Break down Engineering scores by grade", '
    '"Which team in Operations needs the most support?"]'
)


async def generate_followups(
    question: str,
    answer: str,
    company_name: str,
    question_type: str,
    result_df: pd.DataFrame = None,
) -> list[str]:
    """Generate 3 suggested follow-up questions tightly anchored to the Q&A."""
    try:
        llm = get_llm_client()

        # Extract key entities from the result_df to ground follow-ups in real data
        entity_context = ""
        if result_df is not None and not result_df.empty:
            str_cols = result_df.select_dtypes(include=["object"]).columns.tolist()
            num_cols = result_df.select_dtypes(include=["number"]).columns.tolist()
            entities = []
            for col in str_cols[:2]:
                vals = result_df[col].dropna().unique().tolist()[:6]
                entities.append(f"{col}: {', '.join(str(v) for v in vals)}")
            if num_cols:
                col = num_cols[0]
                entities.append(
                    f"{col} range: {result_df[col].min():.2f} – {result_df[col].max():.2f}"
                )
            entity_context = "\nData entities in result:\n" + "\n".join(entities)

        prompt = (
            f"Company: {company_name}\n"
            f"Question type: {question_type}\n"
            f"User's question: {question}\n"
            f"Answer (first 500 chars): {answer[:500]}"
            f"{entity_context}\n\n"
            "Generate 3 follow-up questions that directly continue from this specific question and answer:"
        )
        result = await llm.complete_json(
            system=_FOLLOWUP_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0.2,
        )
        if isinstance(result, list) and len(result) >= 1:
            return [str(q) for q in result[:3]]
        return []
    except Exception as e:
        logger.warning("followup_generation_failed", error=str(e))
        return []


def suggest_chart_type(
    question_type: str,
    result_df: pd.DataFrame,
    classification: dict[str, Any],
) -> Optional[dict]:
    """
    Return a chart hint dict based on question type and result shape.

    Shape: { "type": "bar"|"pie"|"line"|"table", "x": col, "y": col, "title": str }
    """
    if result_df.empty or len(result_df) < 2:
        return None

    cols = result_df.columns.tolist()
    numeric_cols = result_df.select_dtypes(include=["number"]).columns.tolist()
    str_cols = result_df.select_dtypes(include=["object"]).columns.tolist()

    if not numeric_cols:
        return None

    y_col = numeric_cols[0]
    x_col = str_cols[0] if str_cols else cols[0]

    date_col = next(
        (
            c
            for c in cols
            if any(k in c.lower() for k in ["date", "month", "year", "time", "period"])
        ),
        None,
    )
    if date_col and len(result_df) > 3:
        return {"type": "line", "x": date_col, "y": y_col, "title": f"{y_col} over time"}

    if question_type in ("distribution", "percentage", "breakdown") or (
        len(result_df) <= 6 and question_type in ("ranking", "aggregation", "comparison")
    ):
        return {"type": "pie", "x": x_col, "y": y_col, "title": f"{y_col} by {x_col}"}

    if question_type in ("ranking", "aggregation", "comparison", "calculation"):
        return {"type": "bar", "x": x_col, "y": y_col, "title": f"{y_col} by {x_col}"}

    if len(cols) >= 3 or question_type in ("list", "filter"):
        return {"type": "table", "x": x_col, "y": y_col, "title": "Results"}

    return {"type": "bar", "x": x_col, "y": y_col, "title": f"{y_col} by {x_col}"}



