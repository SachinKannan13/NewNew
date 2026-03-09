from typing import Any, Optional

from src.utils.llm_client import get_llm_client
from src.utils.logger import get_logger

logger = get_logger(__name__)

# All supported question types
QUESTION_TYPES = {
    "simple", "aggregation", "calculation", "count", "list",
    "ranking", "comparison", "single_intent", "multi_intent",
    "trend", "distribution", "analytics", "insights", "recommendations",
}

WEB_SEARCH_TYPES = {"analytics", "insights", "recommendations"}

# Web search should run only when external benchmarking context is requested.
_WEB_SEARCH_EXTERNAL_KEYWORDS = (
    "benchmark",
    "industry",
    "market",
    "sector",
    "compared to industry",
    "global average",
    "national average",
    "external",
    "best practice",
    "industry standard",
    "peer companies",
    "competitors",
)


def _requires_web_search(question_type: str, question: str) -> bool:
    """
    Trigger web search only for external benchmark/comparison style questions.
    Pure local-dataset analysis should not trigger web search.
    """
    if question_type not in WEB_SEARCH_TYPES:
        return False
    q = question.lower()
    return any(kw in q for kw in _WEB_SEARCH_EXTERNAL_KEYWORDS)

_SYSTEM_PROMPT = """You are a question classifier for an employee survey analytics chatbot.

Classify the user's question into exactly one of these types:
- simple: Basic factual question about data
- aggregation: Average, sum, count, group by
- calculation: Computed metric, score calculation
- count: How many, number of
- list: List all values of a column
- ranking: Best, worst, top N, bottom N
- comparison: Compare A vs B, differences, gaps
- single_intent: One clear analytical goal, deep analysis of one topic
- multi_intent: Multiple analytical goals in one question
- trend: Over time, monthly, yearly
- distribution: Spread, histogram, buckets
- analytics: Deep analytical patterns and findings
- insights: Key findings, drivers, patterns
- recommendations: Action items, suggestions

Return ONLY valid JSON — no markdown, no explanation:
{
  "question_type": "<type>",
  "intent": "<one-sentence description of the analytical goal>",
  "requires_web_search": true/false,
  "aggregation": "<AVG|SUM|COUNT|MIN|MAX|null>",
  "dimensions": ["<column names likely needed>"],
  "metric": "<primary metric column or null>",
  "filters": [],
  "complexity": "<simple|medium|complex>"
}"""


# ── Step 1: Fast keyword pre-filter ──────────────────────────────────────────

# Ordered so the most specific matches (count, list) are checked first.
_KEYWORD_TYPES: list[tuple[str, tuple[str, ...]]] = [
    # "how much" removed: "how much does X score" is usually AVG, not COUNT.
    ("count",           ("how many", "count of", "number of")),
    ("list",            ("list all", "show all", "display all", "what are all", "give me all")),
    # "top " supports sentence-start forms like "Top 5 ...".
    ("ranking",         ("top ", "best ", "worst ", "highest", "lowest", "rank", "bottom ")),
    ("comparison",      ("compare", " vs ", " versus ", "gap between", "difference between")),
    ("aggregation",     ("average", " avg ", " mean ", "sum of", "total ")),
    ("trend",           ("trend", "over time", "monthly", "quarterly", "yearly", "by month", "by year")),
    # "breakdown" is often aggregation ("breakdown by X"), not histogram/distribution.
    ("distribution",    ("distribution", "spread", "histogram", "buckets")),
    ("recommendations", ("recommend", "suggestion", "what should", "how to improve", "action plan")),
    ("insights",        ("insight", "pattern", "driver", "key finding", "what drives")),
    ("analytics",       ("analytic", "deep dive", "investigate")),
]

_AGG_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("AVG",   ("average", "avg", "mean")),
    ("SUM",   ("sum", "total")),
    ("COUNT", ("count", "how many", "number of")),
    ("MIN",   ("minimum", "lowest", "worst", "min")),
    ("MAX",   ("maximum", "highest", "best", "max")),
]

_MULTI_INTENT_COMPOUND_PATTERNS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (
        ("lowest", "worst", "bottom", "least", "highest", "best", "top", "most"),
        (
            "why",
            "how",
            "reason",
            "cause",
            "solve",
            "fix",
            "improve",
            "action",
            "steps",
            "suggest",
            "recommend",
            "what should",
            "what can",
            "plan",
            "drives",
            "contributing",
            "contributes",
            "factors behind",
            "behind this",
            "behind their",
            "behind the",
        ),
    ),
    (
        ("which department", "which team", "which role", "which grade", "which location"),
        (
            "why",
            "how",
            "reason",
            "cause",
            "solve",
            "fix",
            "improve",
            "plan",
            "steps",
            "drives",
            "contributing",
            "factors",
        ),
    ),
]

_LIST_FILTER_OVERRIDE_KEYWORDS = (" for ", " in ", " of ", " from ")


def _is_multi_intent_compound(question: str) -> bool:
    """Detect combined ranking + why/how/action questions."""
    q = question.lower()
    for trigger_group, action_group in _MULTI_INTENT_COMPOUND_PATTERNS:
        has_trigger = any(t in q for t in trigger_group)
        has_action = any(a in q for a in action_group)
        if has_trigger and has_action:
            return True
    return False


def _is_filtered_list(question: str) -> bool:
    """Detect list-like prompts that actually require WHERE filtering."""
    q = question.lower()
    list_triggers = ("show all", "list all", "display all", "give me all")
    has_list = any(t in q for t in list_triggers)
    has_filter = any(f in q for f in _LIST_FILTER_OVERRIDE_KEYWORDS)
    return has_list and has_filter


def pre_classify(question: str) -> Optional[str]:
    """Return a question type based on keyword rules, or None to fall through to LLM."""
    q = question.lower()

    # Priority 1: compound multi-intent ("lowest ... and why/how ...")
    if _is_multi_intent_compound(q):
        return "multi_intent"

    # Priority 2: list-like but filtered ("show all scores for HR")
    if _is_filtered_list(q):
        return "single_intent"

    # Priority 3: prevent "best practice" from misrouting to ranking
    if "best practice" in q:
        return "recommendations"

    for qtype, keywords in _KEYWORD_TYPES:
        if any(k in q for k in keywords):
            return qtype
    return None


# ── Step 2: LLM classification ────────────────────────────────────────────────

async def llm_classify(
    question: str,
    table_summary: str,
    column_names: list[str],
) -> dict[str, Any]:
    """Use LLM to classify a question when keyword pre-filter returns None."""
    llm = get_llm_client()
    user_content = (
        f"Table summary: {table_summary}\n"
        f"Available columns: {', '.join(column_names)}\n\n"
        f"Question: {question}"
    )
    result = await llm.classify(system=_SYSTEM_PROMPT, user_content=user_content)
    if result and isinstance(result, dict):
        return result
    # Fallback
    return _fallback_classification(question)


# ── Public entry point ────────────────────────────────────────────────────────

async def classify_question(
    question: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Two-step classification:
    1. Fast keyword pre-filter
    2. LLM (only if keyword returns None)

    Returns a classification dict.
    """
    # Step 1: keyword pre-filter
    pre_type = pre_classify(question)

    if pre_type is not None:
        logger.debug("question_classified_keyword", type=pre_type)
        complexity = "simple" if pre_type in ("count", "list") else "medium"
        if pre_type == "multi_intent":
            complexity = "complex"
        return {
            "question_type": pre_type,
            "intent": question,
            "requires_web_search": _requires_web_search(pre_type, question),
            "aggregation": _infer_aggregation(pre_type, question),
            "dimensions": metadata.get("primary_dimension_columns", []),
            "metric": metadata.get("primary_metric_column"),
            "filters": [],
            "complexity": complexity,
        }

    # Step 2: LLM classification
    table_summary = metadata.get("table_summary", "Employee survey dataset")
    column_names = list(metadata.get("column_roles", {}).keys())

    result = await llm_classify(question, table_summary, column_names)
    logger.debug("question_classified_llm", type=result.get("question_type"))

    # Ensure requires_web_search is consistent with type and question content.
    q_type = result.get("question_type", "simple")
    result["requires_web_search"] = _requires_web_search(q_type, question)

    return result


def _infer_aggregation(question_type: str, question: str) -> Optional[str]:
    q = question.lower()
    for agg, keywords in _AGG_KEYWORDS:
        if any(k in q for k in keywords):
            return agg
    if question_type in ("aggregation", "calculation"):
        return "AVG"
    if question_type == "count":
        return "COUNT"
    return None


def _fallback_classification(question: str) -> dict[str, Any]:
    return {
        "question_type": "simple",
        "intent": question,
        "requires_web_search": False,
        "aggregation": None,
        "dimensions": [],
        "metric": None,
        "filters": [],
        "complexity": "simple",
    }
