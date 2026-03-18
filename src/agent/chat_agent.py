"""
Simplified chat agent — 2 LLM calls per question:
  1. Understand + Generate SQL  (single LLM call)
  2. Compose Answer + Follow-ups (single LLM call)
"""
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from src.agent.session_manager import SessionState, get_session_manager
from src.cache.company_cache import get_company_cache
from src.cache.query_cache import get_query_cache
from src.data.data_cleaner import clean_dataframe
from src.data.schema_analyzer import analyze_schema
from src.data.supabase_loader import get_supabase_loader
from src.pipeline.answer_composer import compose_answer, suggest_chart_type
from src.pipeline.sql_executor import (
    SQLExecutionError,
    build_empty_hint,
    execute_multiple,
    merge_results,
)
from src.pipeline.sql_generator import understand_and_generate_sql
from src.security.guardrails import GuardrailViolation, check_guardrails
from src.security.sql_validator import SQLValidationError, validate_sql
from src.utils.logger import get_logger

logger = get_logger(__name__)

NO_DATASET_MESSAGE = "No company dataset is currently loaded. Please select a company first."
SWITCH_CONTROLLED_MESSAGE = (
    "Company switching is controlled by the system selector. "
    "Please select the desired company using the company selection menu."
)
_SWITCH_KEYWORDS = (
    "load ",
    "switch",
    "change",
    "use ",
    "set ",
    "fetch ",
    "show data for",
    "give data for",
)


@dataclass
class ChatResponse:
    session_id: str
    response: str
    question_type: str
    company: Optional[str]
    from_cache: bool
    pipeline_steps: list[str]
    error: Optional[str] = None
    suggested_followups: list[str] = None
    chart_hint: Optional[dict] = None

    def __post_init__(self):
        if self.suggested_followups is None:
            self.suggested_followups = []


async def handle_message(
    session_id: str,
    message: str,
    prefetched_df: Optional[pd.DataFrame] = None,
    prefetched_metadata: Optional[dict[str, Any]] = None,
    prefetched_company: Optional[str] = None,
) -> ChatResponse:
    """
    Simplified 2-step pipeline:
      Step 1: understand_and_generate_sql (1 LLM call)
      Step 2: compose_answer + followups  (1 LLM call)
    """
    steps: list[str] = []
    original_message = message
    session = get_session_manager().get_or_create(session_id)

    if prefetched_company and session.company_name != prefetched_company:
        session.switch_company(prefetched_company)
        get_query_cache().clear_session(session_id)

    if _is_company_switch_message(message):
        return ChatResponse(
            session_id=session_id,
            response=SWITCH_CONTROLLED_MESSAGE,
            question_type="switch_controlled",
            company=session.company_name,
            from_cache=False,
            pipeline_steps=["switch_controlled"],
        )

    if not session.company_name:
        return ChatResponse(
            session_id=session_id,
            response=NO_DATASET_MESSAGE,
            question_type="no_dataset",
            company=None,
            from_cache=False,
            pipeline_steps=["no_dataset"],
        )

    # Load data
    steps.append("load_data")
    if prefetched_df is not None:
        df = prefetched_df
        metadata = prefetched_metadata or await analyze_schema(df)
    else:
        df, metadata = await _ensure_company_data(session)
        if df is None:
            return ChatResponse(
                session_id=session_id,
                response=metadata.get("error", "Failed to load company data."),
                question_type="error",
                company=session.company_name,
                from_cache=False,
                pipeline_steps=steps,
                error=metadata.get("error"),
            )

    # Guardrails
    try:
        check_guardrails(message)
    except GuardrailViolation as e:
        return ChatResponse(
            session_id=session_id,
            response=str(e),
            question_type="guardrail_block",
            company=session.company_name,
            from_cache=False,
            pipeline_steps=steps + ["guardrails"],
            error=str(e),
        )

    # Cache check
    steps.append("cache_check")
    query_cache = get_query_cache()
    cached = query_cache.get(session_id, message)
    if cached:
        _, cached_response = cached
        return ChatResponse(
            session_id=session_id,
            response=cached_response,
            question_type="cached",
            company=session.company_name,
            from_cache=True,
            pipeline_steps=steps + ["cache_hit"],
        )

    # ── STEP 1: Understand + Generate SQL (1 LLM call) ──
    steps.append("understand_and_generate_sql")
    try:
        sql_result = await understand_and_generate_sql(
            raw_question=message,
            metadata=metadata,
            df=df,
            conversation_history=session.get_history_dicts(),
            previous_sql=session.last_successful_sql,
        )
    except Exception as e:
        logger.error("step1_failed", error=str(e))
        return ChatResponse(
            session_id=session_id,
            response="I encountered an issue processing your query. Please try rephrasing.",
            question_type="error",
            company=session.company_name,
            from_cache=False,
            pipeline_steps=steps,
            error=str(e),
        )

    corrected_question = sql_result["corrected_question"]
    question_type = sql_result["question_type"]
    classification = sql_result["classification"]
    sql_queries = sql_result["sql_queries"]

    if corrected_question != message:
        logger.info("query_corrected", original=message, corrected=corrected_question)

    # Execute SQL
    steps.append("execute_sql")
    result_df = pd.DataFrame()
    hint_msg = ""
    try:
        for sql in sql_queries:
            validate_sql(sql, allowed_tables={"dataset"})

        result_dfs = execute_multiple(sql_queries, df)
        result_df = merge_results(result_dfs)

        if not result_df.empty and sql_queries:
            session.set_last_sql(sql_queries[0])

        if result_df.empty and sql_queries:
            hint_msg = build_empty_hint(sql_queries[0], df, classification, metadata)

    except (SQLExecutionError, SQLValidationError) as e:
        logger.error("sql_execution_failed", error=str(e))
        hint_msg = str(e)
    except Exception as e:
        logger.error("sql_pipeline_error", error=str(e))
        hint_msg = "I encountered an issue processing your query."

    # ── STEP 2: Compose Answer + Follow-ups (1 LLM call) ──
    steps.append("compose_answer")
    ctx = hint_msg if (result_df.empty and hint_msg) else ""
    followups = []
    try:
        response, followups = await compose_answer(
            question=corrected_question,
            classification=classification,
            result_df=result_df,
            web_context=ctx,
            conversation_history=session.get_history_dicts(),
            company_name=session.company_name or "",
        )
    except Exception as e:
        logger.error("compose_answer_error", error=str(e))
        response = hint_msg or "I'm sorry, I encountered an error. Please try rephrasing your question."

    # Chart hint (keyword logic, no LLM)
    chart_hint = None
    if not result_df.empty and question_type not in ("error", "no_dataset", "switch_controlled"):
        chart_hint = suggest_chart_type(question_type, result_df, classification)

    # Cache successful result
    if not result_df.empty:
        query_cache.set(
            session_id=session_id,
            question=message,
            result_df=result_df,
            response=response,
        )

    # Save turn to session history
    is_error_turn = (result_df.empty and bool(hint_msg)) or question_type == "error"
    session.add_turn(
        question=original_message,
        answer=response,
        question_type=question_type,
        is_error=is_error_turn,
    )

    return ChatResponse(
        session_id=session_id,
        response=response,
        question_type=question_type,
        company=session.company_name,
        from_cache=False,
        pipeline_steps=steps,
        suggested_followups=followups,
        chart_hint=chart_hint,
    )


async def _ensure_company_data(session: SessionState) -> tuple[Optional[pd.DataFrame], dict]:
    """Return (df, metadata) from cache or fresh fetch."""
    company_name = session.company_name
    if not company_name:
        return None, {"error": NO_DATASET_MESSAGE}

    role = str(session.role or "").lower()
    is_admin = role in {"admin", "developer"}
    loader = get_supabase_loader()

    if not is_admin:
        if not session.employee_code:
            return None, {"error": "User identity is incomplete."}
        try:
            raw_df = loader.fetch_employee_data(company_name, session.employee_code)
        except ValueError as e:
            return None, {"error": str(e)}
        except Exception as e:
            logger.error("supabase_fetch_employee_error", company=company_name, error=str(e))
            return None, {"error": f"Failed to load data for '{company_name}': {e}"}

        df = clean_dataframe(raw_df)
        metadata = await analyze_schema(df)
        return df, metadata

    company_cache = get_company_cache()
    cached = company_cache.get(company_name)
    if cached:
        return cached

    try:
        raw_df = loader.fetch_company_data(company_name)
    except ValueError as e:
        return None, {"error": str(e)}
    except Exception as e:
        logger.error("supabase_fetch_error", company=company_name, error=str(e))
        return None, {"error": f"Failed to load data for '{company_name}': {e}"}

    df = clean_dataframe(raw_df)
    metadata = await analyze_schema(df)
    company_cache.set(company_name, df, metadata)
    return df, metadata


def _is_company_switch_message(message: str) -> bool:
    msg = message.lower().strip()
    if not msg:
        return False
    return any(k in msg for k in _SWITCH_KEYWORDS)
