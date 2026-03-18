import asyncio
import json
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent.chat_agent import ChatResponse as AgentChatResponse
from src.agent.chat_agent import handle_message
from src.agent.session_manager import get_session_manager
from src.cache.company_cache import get_company_cache
from src.cache.query_cache import get_query_cache
from src.config.settings import get_settings
from src.data.chat_history_store import get_chat_history_store
from src.data.data_cleaner import clean_dataframe
from src.data.schema_analyzer import analyze_schema
from src.data.supabase_loader import get_supabase_loader
from src.pipeline.answer_composer import (
    _extract_followups,
    stream_answer,
    suggest_chart_type,
)
from src.pipeline.sql_executor import execute_multiple, merge_results
from src.pipeline.sql_generator import understand_and_generate_sql
from src.security.guardrails import GuardrailViolation, check_guardrails
from src.security.sql_validator import validate_sql
from src.utils.logger import get_logger
from src.utils.text_utils import sanitize_company_name

logger = get_logger(__name__)

router = APIRouter()


def _is_admin_role(role: str) -> bool:
    return role in {"admin", "developer"}


async def _load_scoped_dataset(
    company_raw: str,
    company_key: str,
    role: str,
    employee_code: str,
    session=None,
) -> tuple:
    loader = get_supabase_loader()

    table_candidates = []
    for name in (company_raw, company_key):
        n = (name or "").strip()
        if n and n not in table_candidates:
            table_candidates.append(n)

    if session is not None:
        scoped_cached = session.get_scoped_dataset(company_key, role, employee_code)
        if scoped_cached is not None:
            logger.info("cache_hit", layer="session_dataset", company=company_key)
            return scoped_cached

    if _is_admin_role(role):
        company_cache = get_company_cache()
        cached = company_cache.get(company_key)
        if cached:
            logger.info("cache_hit", layer="company_cache", company=company_key)
            if session is not None:
                df, metadata = cached
                session.set_scoped_dataset(company_key, role, employee_code, df, metadata)
            return cached

        logger.info("cache_miss", layer="company_cache", company=company_key)
        last_error = None
        for table_name in table_candidates:
            try:
                raw_df = loader.fetch_company_data(table_name)
                df = clean_dataframe(raw_df)
                metadata = await analyze_schema(df)
                company_cache.set(company_key, df, metadata)
                if session is not None:
                    session.set_scoped_dataset(company_key, role, employee_code, df, metadata)
                return df, metadata
            except ValueError as e:
                last_error = e
                continue
        if last_error:
            raise last_error
        raise ValueError(f"No data found for company '{company_raw}'.")

    last_error = None
    for table_name in table_candidates:
        try:
            raw_df = loader.fetch_employee_data(table_name, employee_code)
            df = clean_dataframe(raw_df)
            metadata = await analyze_schema(df)
            if session is not None:
                session.set_scoped_dataset(company_key, role, employee_code, df, metadata)
            return df, metadata
        except ValueError as e:
            last_error = e
            continue
    if last_error:
        raise last_error
    raise ValueError("No data found for your employee account in this company.")


class ChatRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["user-abc-123"],
    )
    message: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=4000,
        examples=["hi"],
    )
    company: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["AcmeCorp"],
    )
    employee_code: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["EMP001"],
    )
    role: str = Field(
        default="admin",
        examples=["admin"],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "session_id": "user-abc-123",
                    "message": "What is the average score by department?",
                    "company": "AcmeCorp",
                    "employee_code": "EMP001",
                    "role": "admin",
                },
            ]
        }
    }


class ChatResponse(BaseModel):
    session_id: str
    response: Optional[str] = None
    question_type: Optional[str] = None
    company: Optional[str]
    loaded: Optional[bool] = None
    from_cache: bool = False
    pipeline_steps: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    suggested_followups: list[str] = Field(default_factory=list)
    chart_hint: Optional[dict] = None


class SessionResetRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        examples=["user-abc-123"],
    )


class SessionResetResponse(BaseModel):
    session_id: str
    status: str


class HealthResponse(BaseModel):
    status: str
    version: str
    build: str
    build_ts: str
    pipeline: str
    active_sessions: int
    cached_companies: list[str]


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message and return a response."""
    try:
        session = get_session_manager().get_or_create(request.session_id)
        employee_code = request.employee_code.strip()
        company_raw = request.company.strip()
        company = sanitize_company_name(company_raw)
        role = request.role.strip().lower()
        if not employee_code or not company:
            raise HTTPException(status_code=401, detail="Invalid token payload.")

        if not request.message:
            raise HTTPException(status_code=400, detail="'message' is required.")
        try:
            check_guardrails(request.message)
        except GuardrailViolation as e:
            raise HTTPException(status_code=400, detail=str(e))

        session.set_identity(employee_code=employee_code, role=role)
        if session.company_name != company:
            session.switch_company(company)
            get_query_cache().clear_session(request.session_id)

        try:
            df, metadata = await _load_scoped_dataset(
                company_raw, company, role, employee_code, session=session,
            )
        except ValueError as e:
            text = str(e)
            status = 404 if "No data found for your employee account" in text else 400
            raise HTTPException(status_code=status, detail=text)

        result = await handle_message(
            session_id=request.session_id,
            message=request.message,
            prefetched_df=df,
            prefetched_metadata=metadata,
            prefetched_company=company,
        )

        non_qa_types = {
            "company_set",
            "already_loaded",
            "no_dataset",
            "switch_controlled",
        }
        if result.question_type not in non_qa_types:
            await asyncio.to_thread(
                get_chat_history_store().save_turn,
                question=request.message,
                answer=result.response,
                category=result.question_type,
            )

        return ChatResponse(
            session_id=result.session_id,
            response=result.response,
            question_type=result.question_type,
            company=result.company,
            loaded=True,
            from_cache=result.from_cache,
            pipeline_steps=result.pipeline_steps,
            error=result.error,
            suggested_followups=result.suggested_followups or [],
            chart_hint=result.chart_hint,
        )
    except ValueError as e:
        logger.warning("chat_request_error", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("chat_unhandled_error", error=str(e))
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred. Please try again.",
        )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream a chat response token by token (SSE-style NDJSON).
    Each chunk: {"token": "...", "done": false}
    Final chunk: {"done": true, "followups": [...], "chart_hint": {...}, "question_type": "..."}
    """
    from src.agent.chat_agent import (
        SWITCH_CONTROLLED_MESSAGE,
        _is_company_switch_message,
    )

    if not request.message:
        raise HTTPException(status_code=400, detail="message is required for streaming")
    try:
        check_guardrails(request.message)
    except GuardrailViolation as e:
        raise HTTPException(status_code=400, detail=str(e))

    async def event_stream():
        session = get_session_manager().get_or_create(request.session_id)
        employee_code = request.employee_code.strip()
        company_raw = request.company.strip()
        company = sanitize_company_name(company_raw)
        role = request.role.strip().lower()
        if not employee_code or not company:
            raise HTTPException(status_code=400, detail="company and employee_code are required.")

        session.set_identity(employee_code=employee_code, role=role)
        if session.company_name != company:
            session.switch_company(company)
            get_query_cache().clear_session(request.session_id)

        if _is_company_switch_message(request.message):
            yield json.dumps({"token": SWITCH_CONTROLLED_MESSAGE, "done": False}) + "\n"
            yield json.dumps({
                "done": True, "followups": [], "chart_hint": None,
                "question_type": "switch_controlled",
            }) + "\n"
            return

        try:
            df, metadata = await _load_scoped_dataset(
                company_raw, company, role, employee_code, session=session,
            )
        except ValueError as e:
            err = str(e)
            yield json.dumps({"token": err, "done": False}) + "\n"
            yield json.dumps({
                "done": True, "followups": [], "chart_hint": None,
                "question_type": "error",
            }) + "\n"
            return

        # ── STEP 1: Understand + Generate SQL (1 LLM call) ──
        history = (
            session.get_successful_history_dicts()
            if hasattr(session, "get_successful_history_dicts")
            else []
        )
        try:
            sql_result = await understand_and_generate_sql(
                raw_question=request.message,
                metadata=metadata,
                df=df,
                conversation_history=history,
                previous_sql=session.last_successful_sql,
            )
        except Exception as exc:
            logger.error("stream_step1_failed", error=str(exc))
            yield json.dumps({"token": "I encountered an issue processing your query.", "done": False}) + "\n"
            yield json.dumps({
                "done": True, "followups": [], "chart_hint": None,
                "question_type": "error",
            }) + "\n"
            return

        corrected_question = sql_result["corrected_question"]
        classification = sql_result["classification"]
        sql_queries = sql_result["sql_queries"]

        # Execute SQL
        result_df = pd.DataFrame()
        try:
            for sql in sql_queries:
                validate_sql(sql, allowed_tables={"dataset"})
            result_dfs = execute_multiple(sql_queries, df)
            result_df = merge_results(result_dfs)
            if not result_df.empty and sql_queries:
                session.set_last_sql(sql_queries[0])
        except Exception:
            pass

        # ── STEP 2: Stream Answer (1 LLM call, streamed) ──
        full_response = []
        async for chunk in stream_answer(
            question=corrected_question,
            classification=classification,
            result_df=result_df,
            web_context="",
            conversation_history=session.get_history_dicts(),
            company_name=company,
        ):
            full_response.append(chunk)
            yield json.dumps({"token": chunk, "done": False}) + "\n"

        complete_response = "".join(full_response)
        clean_response, followups = _extract_followups(complete_response)

        chart_hint = None
        if not result_df.empty:
            chart_hint = suggest_chart_type(
                classification.get("question_type", "simple"),
                result_df,
                classification,
            )

        session.add_turn(
            question=request.message,
            answer=clean_response,
            question_type=classification.get("question_type", "simple"),
            is_error=result_df.empty,
        )

        yield json.dumps({
            "done": True,
            "followups": followups,
            "chart_hint": chart_hint,
            "question_type": classification.get("question_type", "simple"),
        }) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    from main import BUILD_TIMESTAMP, BUILD_VERSION

    settings = get_settings()
    session_mgr = get_session_manager()
    company_cache = get_company_cache()

    return HealthResponse(
        status="ok",
        version=settings.api_version,
        build=BUILD_VERSION,
        build_ts=BUILD_TIMESTAMP,
        pipeline="optimized (2 LLM calls)",
        active_sessions=session_mgr.active_count(),
        cached_companies=list(company_cache.info().keys()),
    )


@router.get("/companies")
async def get_companies():
    """Return available company tables from Supabase public schema."""
    try:
        companies = get_supabase_loader().list_public_tables()
        return {
            "success": True,
            "companies": companies,
        }
    except Exception as e:
        logger.error("companies_fetch_failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=(
                "Failed to fetch companies. Ensure RPC function get_all_tables() exists "
                "and Supabase credentials are valid."
            ),
        )


@router.post("/session/reset", response_model=SessionResetResponse)
async def reset_session(request: SessionResetRequest):
    """Clear session state and Q&A cache for a session."""
    session_mgr = get_session_manager()
    query_cache = get_query_cache()

    session_mgr.reset(request.session_id)
    query_cache.clear_session(request.session_id)

    logger.info("session_reset_via_api", session_id=request.session_id)
    return SessionResetResponse(
        session_id=request.session_id,
        status="reset",
    )


@router.get("/cache/info")
async def cache_info():
    """Debug endpoint: show cache status."""
    settings = get_settings()
    if not settings.debug:
        raise HTTPException(status_code=404, detail="Not found")

    company_cache = get_company_cache()
    query_cache = get_query_cache()
    return {
        "company_cache": company_cache.info(),
        "query_cache_size": query_cache.size(),
    }
