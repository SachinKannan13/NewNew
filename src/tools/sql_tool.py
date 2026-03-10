from __future__ import annotations

from typing import Any

import pandas as pd

from src.pipeline.question_classifier import classify_question
from src.pipeline.sql_executor import SQLExecutionError, build_empty_hint, execute_multiple, merge_results
from src.pipeline.sql_generator import generate_sql
from src.security.sql_validator import SQLValidationError, validate_sql
from src.tools.base import BaseTool, ToolResult


class SQLTool(BaseTool):
    name = "sql"

    async def run(self, payload: dict[str, Any]) -> ToolResult:
        message: str = payload["message"]
        metadata: dict[str, Any] = payload["metadata"]
        df: pd.DataFrame = payload["df"]
        previous_sql: str | None = payload.get("previous_sql")

        try:
            classification = await classify_question(message, metadata)
            sql_queries = await generate_sql(message, classification, metadata, df, previous_sql=previous_sql)
            for sql in sql_queries:
                validate_sql(sql, allowed_tables={"dataset"})
            results = execute_multiple(sql_queries, df)
            result_df = merge_results(results)
            hint_msg = ""
            if result_df.empty and sql_queries:
                hint_msg = build_empty_hint(sql_queries[0], df, classification, metadata)

            return ToolResult(
                name=self.name,
                success=True,
                output={
                    "classification": classification,
                    "question_type": classification.get("question_type", "simple"),
                    "sql_queries": sql_queries,
                    "result_df": result_df,
                    "hint_msg": hint_msg,
                },
            )
        except (SQLExecutionError, SQLValidationError, ValueError) as e:
            return ToolResult(name=self.name, success=False, error=str(e), output={"result_df": pd.DataFrame()})
        except Exception as e:  # pragma: no cover
            return ToolResult(name=self.name, success=False, error=str(e), output={"result_df": pd.DataFrame()})
