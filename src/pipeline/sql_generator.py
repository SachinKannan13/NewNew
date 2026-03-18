import difflib
from typing import Any, Optional

import pandas as pd

from src.utils.llm_client import get_llm_client
from src.utils.logger import get_logger
from src.utils.text_utils import strip_markdown_fences

logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are an expert SQL generator for SQLite.

The data is loaded into an in-memory SQLite table called "dataset".
Always use exact column names in double quotes: "ColumnName".

STRICT RULES:
1. Table name is always: dataset
2. Always quote column names in double quotes: "ColumnName"
3. SCORE / METRIC QUESTIONS - always use AVG, never SUM or raw values:
   AVG(CAST("Score" AS REAL)) AS avg_score
4. For sums: SUM(CAST("ColumnName" AS REAL))
5. For ranking: ORDER BY avg_score DESC/ASC + LIMIT N
6. For comparisons: use CASE WHEN pivot queries
7. For multi-intent: separate queries with ---SQL_BREAK---
8. NEVER use column names not in the provided schema
9. For date grouping: strftime('%Y-%m', "date_col") AS month
10. Always end with semicolon
11. STRING FILTERS - use the EXACT value from the "Exact distinct values" list provided.
    Use COLLATE NOCASE for safety: WHERE "col" = 'Value' COLLATE NOCASE
12. For "highest/best/top": ORDER BY avg_score DESC
    For "lowest/worst/bottom": ORDER BY avg_score ASC

SCORE AVERAGING RULE (critical):
When a user asks about a score (highest score, lowest score, average score, score by X):
- ALWAYS GROUP BY the dimension and compute AVG per group
- NEVER return raw individual Score rows
- Pattern: SELECT "Dim", AVG(CAST("Score" AS REAL)) AS avg_score FROM dataset GROUP BY "Dim" ORDER BY avg_score DESC

LOWEST / WORST / MINIMUM RULE (critical):
When a user asks "which is the lowest", "worst performing", "least score", "minimum score",
"which needs the most attention", "bottom department", or any similar question:
- ALWAYS return ALL groups with their scores, ordered ASC (lowest first)
- NEVER use a MIN() subquery that returns only 1 row
- NEVER use LIMIT 1 unless the user explicitly says "give me only one" or "single lowest"
- This applies to ALL dimensions: departments, teams, grades, roles, locations - everything
- Correct pattern:
    SELECT "Dept", AVG(CAST("Score" AS REAL)) AS avg_score
    FROM dataset
    GROUP BY "Dept"
    ORDER BY avg_score ASC;
- Wrong pattern (never do this):
    SELECT "Dept" FROM dataset WHERE "Score" = (SELECT MIN("Score") FROM dataset);

HIGHEST / BEST / MAXIMUM RULE (same logic):
- ALWAYS return ALL groups ordered DESC (highest first)
- NEVER use a MAX() subquery that returns only 1 row
- NEVER use LIMIT 1 unless user explicitly asks for a single result
- Correct pattern:
    SELECT "Dept", AVG(CAST("Score" AS REAL)) AS avg_score
    FROM dataset
    GROUP BY "Dept"
    ORDER BY avg_score DESC;

LIMIT RULE:
- Only add LIMIT N when the user explicitly asks for "top N", "bottom N", "top 5", etc.
- For "which is the lowest/highest" with no N specified: NO LIMIT - return all groups
- For "top performing departments": LIMIT 10 is reasonable
- For "lowest scoring department": NO LIMIT - return all departments so context is complete

COUNT RULE:
- For "how many employees", "how many respondents": SELECT COUNT(*) AS total_count FROM dataset;
- For "how many per department": SELECT "Dept", COUNT(*) AS count FROM dataset GROUP BY "Dept" ORDER BY count DESC;

Return ONLY the SQL query. No explanation, no markdown.
For multi-intent, use ---SQL_BREAK--- between each query."""


async def generate_sql(
    question: str,
    classification: dict[str, Any],
    metadata: dict[str, Any],
    df: pd.DataFrame,
    previous_sql: Optional[str] = None,
) -> list[str]:
    """
    Generate SQL query(ies) for the question.

    Returns a list of SQL strings (one per intent for multi-intent questions).
    Validates column names and retries once on failure.
    """
    columns = df.columns.tolist()
    question_type = classification.get("question_type", "simple")

    prompt = _build_prompt(question, classification, metadata, df, columns, previous_sql)

    llm = get_llm_client()
    sql_text = await llm.complete(
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1500,
        temperature=0.0,
    )

    sql_text = strip_markdown_fences(sql_text)
    queries = [q.strip() for q in sql_text.split("---SQL_BREAK---") if q.strip()]

    if not queries:
        logger.warning("sql_llm_returned_empty", question=question[:100])
        fallback = _rule_based_sql(question_type, classification, metadata, columns)
        return [fallback] if fallback else []

    validated = []
    for sql in queries:
        ok, error = _validate_columns(sql, columns)
        if ok:
            validated.append(sql)
        else:
            logger.warning("sql_column_validation_failed", error=error, sql=sql[:200])
            retry_sql = await _retry_with_error(question, sql, error, metadata, df, columns)
            if retry_sql:
                validated.append(retry_sql)
            else:
                fallback = _rule_based_sql(question_type, classification, metadata, columns)
                if fallback:
                    validated.append(fallback)

    if not validated:
        logger.warning("sql_all_queries_failed_validation_using_rule_fallback", question=question[:100])
        fallback = _rule_based_sql(question_type, classification, metadata, columns)
        validated = [fallback] if fallback else ["SELECT * FROM dataset LIMIT 100;"]

    return validated


async def understand_and_generate_sql(
    raw_question: str,
    metadata: dict[str, Any],
    df: pd.DataFrame,
    conversation_history: list[dict],
    previous_sql: Optional[str] = None,
) -> dict[str, Any]:
    """
    Single LLM call: fix typos, classify intent, and generate SQL.
    Returns dict with corrected_question, question_type, sql_queries.
    """
    from src.pipeline.question_classifier import pre_classify, _infer_aggregation

    columns = df.columns.tolist()

    fast_type = pre_classify(raw_question)
    if fast_type:
        classification = {
            "question_type": fast_type,
            "intent": raw_question,
            "aggregation": _infer_aggregation(fast_type, raw_question),
            "dimensions": metadata.get("primary_dimension_columns", []),
            "filters": [],
        }
        sql_queries = await generate_sql(raw_question, classification, metadata, df, previous_sql)
        return {
            "corrected_question": raw_question,
            "question_type": fast_type,
            "classification": classification,
            "sql_queries": sql_queries,
        }

    history_ctx = ""
    if conversation_history:
        recent = conversation_history[-3:]
        lines = []
        for t in recent:
            lines.append(f"User: {t.get('question', '')}")
            lines.append(f"Assistant: {t.get('answer', '')[:150]}")
        history_ctx = "\n".join(lines)

    primary_metric = metadata.get("primary_metric_column", "")
    primary_dims = metadata.get("primary_dimension_columns", [])
    col_roles = metadata.get("column_roles", {})
    object_nunique = df.select_dtypes(include=["object"]).nunique(dropna=True).to_dict()

    role_lines = []
    for col in columns:
        info = col_roles.get(col, {})
        col_type = info.get("type", "unknown")
        role = info.get("role", "unknown")
        is_score = info.get("is_score", False)
        if col_type in ("categorical", "identifier") or (
            df[col].dtype == object and object_nunique.get(col, 0) < 200
        ):
            exact_vals = sorted(df[col].dropna().unique().astype(str).tolist())[:30]
            role_lines.append(f"  '{col}': {col_type}/{role}, EXACT VALUES: {exact_vals}")
        elif col_type == "numeric" or is_score:
            try:
                col_num = pd.to_numeric(df[col], errors="coerce")
                role_lines.append(
                    f"  '{col}': numeric/metric, range=[{col_num.min():.2f}, {col_num.max():.2f}]"
                )
            except Exception:
                role_lines.append(f"  '{col}': numeric/metric")
        else:
            role_lines.append(f"  '{col}': {col_type}/{role}")

    combined_prompt = f"""You must do THREE things in one response:
1. Fix any typos/grammar in the user's question
2. Classify the question type
3. Generate the SQL query

Table: dataset
Columns: {', '.join(f'"{c}"' for c in columns)}
Primary metric: "{primary_metric}"
Primary dimensions: {primary_dims}

Column details:
{chr(10).join(role_lines)}

Sample rows:
{chr(10).join(str(r) for r in df.head(3).to_dict(orient='records'))}
"""
    if history_ctx:
        combined_prompt += f"\nConversation history:\n{history_ctx}\n"
    if previous_sql:
        combined_prompt += f"\nPrevious successful SQL: {previous_sql}\n"

    combined_prompt += f"""
User's raw question: {raw_question}

Return ONLY valid JSON:
{{
  "corrected_question": "<fixed question>",
  "question_type": "<simple|aggregation|ranking|comparison|count|list|trend|distribution|multi_intent|insights|recommendations>",
  "sql": "<the SQL query>"
}}

SQL RULES: Use "dataset" as table, double-quote column names, AVG(CAST("{primary_metric}" AS REAL)) for scores, GROUP BY dimensions. For multi-intent use ---SQL_BREAK--- between queries."""

    llm = get_llm_client()
    result = await llm.complete_json(
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": combined_prompt}],
        max_tokens=1500,
        temperature=0.0,
    )

    if not isinstance(result, dict) or "sql" not in result:
        logger.warning("combined_sql_fallback", question=raw_question[:100])
        classification = {
            "question_type": "simple",
            "intent": raw_question,
            "aggregation": None,
            "dimensions": metadata.get("primary_dimension_columns", []),
            "filters": [],
        }
        sql_queries = await generate_sql(raw_question, classification, metadata, df, previous_sql)
        return {
            "corrected_question": raw_question,
            "question_type": "simple",
            "classification": classification,
            "sql_queries": sql_queries,
        }

    corrected = result.get("corrected_question", raw_question)
    q_type = result.get("question_type", "simple")
    sql_text = strip_markdown_fences(str(result.get("sql", "")))
    queries = [q.strip() for q in sql_text.split("---SQL_BREAK---") if q.strip()]

    classification = {
        "question_type": q_type,
        "intent": corrected,
        "aggregation": _infer_aggregation(q_type, corrected),
        "dimensions": metadata.get("primary_dimension_columns", []),
        "filters": [],
    }

    validated = []
    for sql in queries:
        ok, error = _validate_columns(sql, columns)
        if ok:
            validated.append(sql)
        else:
            logger.warning("combined_sql_validation_failed", error=error)
            retry_sql = await _retry_with_error(corrected, sql, error, metadata, df, columns)
            if retry_sql:
                validated.append(retry_sql)

    if not validated:
        fallback = _rule_based_sql(q_type, classification, metadata, columns)
        validated = [fallback] if fallback else ["SELECT * FROM dataset LIMIT 100;"]

    return {
        "corrected_question": corrected,
        "question_type": q_type,
        "classification": classification,
        "sql_queries": validated,
    }


def _build_prompt(
    question: str,
    classification: dict,
    metadata: dict,
    df: pd.DataFrame,
    columns: list[str],
    previous_sql: Optional[str] = None,
) -> str:
    primary_metric = metadata.get("primary_metric_column", "")
    primary_dims = metadata.get("primary_dimension_columns", [])
    date_col = metadata.get("date_column")
    col_roles = metadata.get("column_roles", {})
    question_type = classification.get("question_type", "simple")
    object_nunique = df.select_dtypes(include=["object"]).nunique(dropna=True).to_dict()

    sample_rows = df.head(3).to_dict(orient="records")
    sample_str = "\n".join(str(row) for row in sample_rows)

    role_lines = []
    for col in columns:
        info = col_roles.get(col, {})
        col_type = info.get("type", "unknown")
        role = info.get("role", "unknown")
        is_score = info.get("is_score", False)

        if col_type in ("categorical", "identifier") or (
            df[col].dtype == object and object_nunique.get(col, 0) < 200
        ):
            exact_vals = sorted(df[col].dropna().unique().astype(str).tolist())[:30]
            role_lines.append(
                f"  '{col}': {col_type}/{role}, is_score={is_score}, "
                f"EXACT VALUES: {exact_vals}"
            )
        elif col_type == "numeric" or is_score:
            try:
                col_num = pd.to_numeric(df[col], errors="coerce")
                role_lines.append(
                    f"  '{col}': numeric/metric, is_score={is_score}, "
                    f"range=[{col_num.min():.2f}, {col_num.max():.2f}], "
                    f"mean={col_num.mean():.2f}"
                )
            except Exception:
                role_lines.append(f"  '{col}': numeric/metric, is_score={is_score}")
        else:
            role_lines.append(f"  '{col}': {col_type}/{role}, is_score={is_score}")

    role_summary = "\n".join(role_lines)

    prompt = f"""Table name: dataset
Available columns: {', '.join(f'"{c}"' for c in columns)}
Primary metric/score column: "{primary_metric}"
Primary dimension columns: {primary_dims}
Date column: {f'"{date_col}"' if date_col else 'null'}

Column details (use EXACT VALUES listed for WHERE filters):
{role_summary}

Classification:
- Question type: {question_type}
- Intent: {classification.get('intent', question)}
- Aggregation: {classification.get('aggregation', 'none')}
- Dimensions needed: {classification.get('dimensions', [])}
- Filters: {classification.get('filters', [])}

Sample rows:
{sample_str}

User question: {question}

IMPORTANT REMINDERS:
- Score questions -> always GROUP BY dimension, use AVG(CAST("{primary_metric}" AS REAL)) AS avg_score
- String WHERE values -> use EXACT values from the list above, COLLATE NOCASE for safety
- Table is always "dataset", column names always in double quotes"""

    if previous_sql:
        prompt += f"\n\nPrevious successful SQL (context only): {previous_sql}"

    if question_type in ("aggregation", "calculation", "simple"):
        if primary_metric:
            prompt += (
                "\n\nFor score/metric questions: "
                f'SELECT "dim_col", AVG(CAST("{primary_metric}" AS REAL)) AS avg_score '
                'FROM dataset GROUP BY "dim_col" ORDER BY avg_score DESC;'
                "\nDo NOT add LIMIT unless user explicitly asked for top/bottom N."
            )
    elif question_type == "ranking":
        prompt += (
            "\n\nRanking: GROUP BY dimension, AVG score, ORDER BY avg_score DESC/ASC."
            "\nFor 'lowest/worst/highest/best' with no N specified: NO LIMIT - return ALL groups."
            "\nOnly use LIMIT N if user said 'top 5', 'bottom 3', etc."
        )
    elif question_type == "comparison":
        prompt += "\n\nComparison: use CASE WHEN pivot to show values side-by-side with gap column."
    elif question_type == "multi_intent":
        prompt += "\n\nMulti-intent: generate separate SQL queries separated by ---SQL_BREAK---."
    elif question_type == "trend":
        prompt += f"\n\nTrend: GROUP BY date using strftime('%Y-%m', \"{date_col}\") AS month."
    elif question_type == "single_intent":
        prompt += "\n\nDeep analysis: fetch all rows for the relevant filter with SELECT *."
    elif question_type in ("insights", "analytics", "recommendations"):
        prompt += (
            "\n\nFor insights/recommendations: return aggregated scores grouped by all "
            "relevant dimensions. Include AVG, MIN, MAX, COUNT per group."
            "\nDo NOT add LIMIT - return all groups so the full picture is visible."
        )

    return prompt


def _validate_columns(sql: str, valid_columns: list[str]) -> tuple[bool, str]:
    """Check that all double-quoted identifiers in SQL exist in the schema."""
    import re

    quoted = re.findall(r'"([^"]+)"', sql)
    quoted = [q for q in quoted if q.lower() != "dataset"]

    for col in quoted:
        if col not in valid_columns:
            close = difflib.get_close_matches(col, valid_columns, n=1, cutoff=0.75)
            suggestion = f" Did you mean '{close[0]}'?" if close else ""
            return False, f"Column '{col}' not found in schema.{suggestion}"

    return True, ""


async def _retry_with_error(
    question: str,
    bad_sql: str,
    error: str,
    metadata: dict,
    df: pd.DataFrame,
    columns: list[str],
) -> Optional[str]:
    """Retry SQL generation with error context."""
    value_hints = []
    for col in df.select_dtypes(include=["object"]).columns:
        vals = sorted(df[col].dropna().unique().astype(str).tolist())[:15]
        value_hints.append(f"  '{col}': {vals}")

    llm = get_llm_client()
    prompt = f"""The following SQL has an error:

{bad_sql}

Error: {error}

Available columns (exact, double-quoted): {', '.join(f'"{c}"' for c in columns)}

Exact string values per column:
{chr(10).join(value_hints)}

Fix the SQL. Return ONLY the corrected SQL query, no explanation."""

    result = await llm.complete(
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1000,
        temperature=0.0,
    )
    result = strip_markdown_fences(result)

    ok, _ = _validate_columns(result, columns)
    return result if ok else None


def _rule_based_sql(
    question_type: str,
    classification: dict,
    metadata: dict,
    columns: list[str],
) -> Optional[str]:
    """Fallback rule-based SQL for common patterns."""
    primary_metric = metadata.get("primary_metric_column")
    primary_dims = metadata.get("primary_dimension_columns", [])

    if primary_metric and primary_metric not in columns:
        primary_metric = None
    valid_dims = [d for d in primary_dims if d in columns]
    intent = classification.get("intent", "").lower()

    # Determine sort order from intent.
    is_ascending = any(
        k in intent
        for k in ["lowest", "worst", "bottom", "minimum", "least", "needs attention"]
    )
    order = "ASC" if is_ascending else "DESC"

    # Only add LIMIT if the user explicitly asked for "top N" or "bottom N".
    import re

    explicit_n = re.search(r"\b(?:top|bottom)\s+(\d+)\b", intent)
    limit_clause = f"LIMIT {explicit_n.group(1)}" if explicit_n else ""

    if question_type in (
        "aggregation",
        "ranking",
        "calculation",
        "simple",
        "insights",
        "analytics",
        "recommendations",
    ):
        if primary_metric and valid_dims:
            dim = valid_dims[0]
            # For ranking, default to LIMIT 10 only if no explicit limit was requested.
            if question_type == "ranking" and not limit_clause:
                limit_clause = "LIMIT 10"
            return (
                f'SELECT "{dim}", '
                f'AVG(CAST("{primary_metric}" AS REAL)) AS avg_score, '
                f'MIN(CAST("{primary_metric}" AS REAL)) AS min_score, '
                f'MAX(CAST("{primary_metric}" AS REAL)) AS max_score, '
                "COUNT(*) AS response_count "
                "FROM dataset "
                f'GROUP BY "{dim}" '
                f"ORDER BY avg_score {order} "
                f"{limit_clause};"
            ).strip()
        if primary_metric:
            return (
                f'SELECT AVG(CAST("{primary_metric}" AS REAL)) AS avg_score, '
                f'MIN(CAST("{primary_metric}" AS REAL)) AS min_score, '
                f'MAX(CAST("{primary_metric}" AS REAL)) AS max_score, '
                "COUNT(*) AS response_count "
                "FROM dataset;"
            )

    elif question_type == "count":
        return "SELECT COUNT(*) AS total_count FROM dataset;"

    elif question_type == "list":
        dims = classification.get("dimensions", valid_dims)
        if dims and dims[0] in columns:
            return f'SELECT DISTINCT "{dims[0]}" FROM dataset ORDER BY "{dims[0]}";'

    return "SELECT * FROM dataset LIMIT 50;"

