from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.memory.conversation_memory import get_conversation_memory
from src.observability.llm_logger import log_agent_plan, log_tool_usage
from src.observability.metrics import get_metrics, timer
from src.pipeline.answer_composer import compose_answer
from src.security.guardrails import check_guardrails
from src.tools.analytics_tool import AnalyticsTool
from src.tools.chart_tool import ChartTool
from src.tools.rag_tool import RAGTool
from src.tools.sql_tool import SQLTool
from src.utils.llm_client import get_llm_client
from src.utils.logger import get_logger

logger = get_logger(__name__)


_PLANNER_SYSTEM = """You are an agent planner for a business analytics assistant.
Decide which tools to run in order.
Available tools: sql, analytics, rag, chart.
Return JSON only:
{
  "tools": ["sql", "analytics", "chart"],
  "reason": "...",
  "steps": ["..."]
}
Rules:
- Use sql for data questions.
- Use analytics when user asks insights, drivers, anomalies, recommendations.
- Use rag for benchmark/industry/external context.
- Use chart for trend/distribution/comparison/ranking outputs.
"""


@dataclass
class OrchestratorResult:
    response: str
    question_type: str
    classification: dict[str, Any]
    result_df: pd.DataFrame
    chart: dict[str, Any] | None = None
    followups: list[str] = field(default_factory=list)
    tool_outputs: dict[str, Any] = field(default_factory=dict)
    pipeline_steps: list[str] = field(default_factory=list)


def _heuristic_plan(message: str) -> dict:
    q = (message or "").lower()
    tools = ["sql"]
    if any(k in q for k in ["insight", "anomaly", "driver", "recommend", "why"]):
        tools.append("analytics")
    if any(k in q for k in ["benchmark", "industry", "market", "external", "competitor"]):
        tools.append("rag")
    if any(k in q for k in ["trend", "distribution", "compare", "vs", "over time", "chart"]):
        tools.append("chart")
    return {"tools": tools, "reason": "heuristic", "steps": tools}


async def _plan_tools(message: str) -> dict:
    llm = get_llm_client()
    result = await llm.complete_json(
        system=_PLANNER_SYSTEM,
        messages=[{"role": "user", "content": f"User message: {message}"}],
        max_tokens=350,
        temperature=0.0,
    )
    if isinstance(result, dict) and isinstance(result.get("tools"), list):
        return result
    return _heuristic_plan(message)


async def run_agent(
    message: str,
    session,
    metadata: dict[str, Any],
    df: pd.DataFrame,
    conversation_history: list[dict],
    company_name: str,
) -> OrchestratorResult:
    """Orchestrate tools, memory, and final response composition."""
    check_guardrails(message)

    mem = get_conversation_memory(session.session_id)
    mem.store_message("user", message, {"company": company_name})
    context = mem.retrieve_context(message)

    with timer("agent_orchestration_ms"):
        plan = _heuristic_plan(message)
    log_agent_plan(plan)

    tools = {
        "sql": SQLTool(),
        "analytics": AnalyticsTool(),
        "rag": RAGTool(),
        "chart": ChartTool(),
    }

    classification = {
        "question_type": "simple",
        "intent": message,
        "requires_web_search": False,
        "aggregation": None,
        "dimensions": [],
        "filters": [],
    }
    question_type = "simple"
    result_df = pd.DataFrame()
    chart_data = None
    web_context_parts: list[str] = []
    pipeline_steps = ["orchestrator.plan"]
    tool_outputs: dict[str, Any] = {}

    for tool_name in plan.get("tools", ["sql"]):
        tool = tools.get(tool_name)
        if tool is None:
            continue

        payload = {
            "message": message,
            "metadata": metadata,
            "df": df,
            "previous_sql": session.last_successful_sql,
            "result_df": result_df,
            "question_type": question_type,
        }

        with timer(f"tool_{tool_name}_ms"):
            result = await tool.run(payload)

        log_tool_usage(tool_name, result.success, error=result.error)
        pipeline_steps.append(f"tool.{tool_name}")
        tool_outputs[tool_name] = result.output

        if not result.success:
            continue

        if tool_name == "sql":
            classification = result.output.get("classification", classification)
            question_type = result.output.get("question_type", question_type)
            result_df = result.output.get("result_df", result_df)
            sql_queries = result.output.get("sql_queries", [])
            if not result_df.empty and sql_queries:
                session.set_last_sql(sql_queries[0])
            hint = result.output.get("hint_msg")
            if hint:
                web_context_parts.append(hint)

        elif tool_name == "analytics":
            text = result.output.get("analytics_text")
            if text:
                web_context_parts.append(f"Analytics summary: {text}")

        elif tool_name == "rag":
            docs = result.output.get("documents", [])
            if docs:
                rag_context = "\n".join(f"- {d.get('text', '')[:220]}" for d in docs[:4])
                web_context_parts.append(f"External context:\n{rag_context}")

        elif tool_name == "chart":
            chart_data = result.output.get("chart")

    memory_lines = []
    for t in context.get("short_term_memory", [])[-4:]:
        memory_lines.append(f"{t.get('role')}: {t.get('content', '')[:200]}")
    if memory_lines:
        web_context_parts.append("Recent memory:\n" + "\n".join(memory_lines))

    web_context = "\n\n".join(p for p in web_context_parts if p)

    with timer("answer_compose_ms"):
        response, followups = await compose_answer(
            question=message,
            classification=classification,
            result_df=result_df,
            web_context=web_context,
            conversation_history=conversation_history,
            company_name=company_name,
        )

    mem.store_message("assistant", response, {"question_type": question_type})
    get_metrics().incr("agent_requests_total")

    return OrchestratorResult(
        response=response,
        question_type=question_type,
        classification=classification,
        result_df=result_df,
        chart=chart_data,
        followups=followups,
        tool_outputs=tool_outputs,
        pipeline_steps=pipeline_steps,
    )
