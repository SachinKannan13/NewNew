import re


class SQLValidationError(Exception):
    """Raised when SQL fails safety checks."""


_FORBIDDEN = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
)


def _extract_tables(sql: str) -> set[str]:
    table_matches = re.findall(r"\b(?:FROM|JOIN)\s+\"?([A-Za-z0-9_]+)\"?", sql, flags=re.IGNORECASE)
    return {t.lower() for t in table_matches}


def validate_sql(
    sql: str,
    allowed_tables: set[str] | None = None,
    max_joins: int = 6,
) -> None:
    """Validate query safety before execution."""
    query = (sql or "").strip()
    upper = query.upper()

    if not query:
        raise SQLValidationError("Empty SQL query is not allowed.")

    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise SQLValidationError("Only SELECT/CTE queries are allowed.")

    for token in _FORBIDDEN:
        if re.search(rf"\b{token}\b", upper):
            raise SQLValidationError(f"Forbidden SQL operation detected: {token}")

    join_count = len(re.findall(r"\bJOIN\b", upper))
    if join_count > max_joins:
        raise SQLValidationError("Query is too complex: too many JOINs.")

    tables = _extract_tables(query)
    if allowed_tables is not None:
        allowed = {t.lower() for t in allowed_tables}
        disallowed = [t for t in tables if t not in allowed]
        if disallowed:
            raise SQLValidationError(f"Disallowed table reference: {', '.join(disallowed)}")
