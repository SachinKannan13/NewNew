from src.utils.logger import get_logger

logger = get_logger(__name__)


def log_tool_usage(tool: str, success: bool, **kwargs) -> None:
    logger.info("tool_usage", tool=tool, success=success, **kwargs)


def log_llm_usage(stage: str, **kwargs) -> None:
    logger.info("llm_usage", stage=stage, **kwargs)


def log_agent_plan(plan: dict) -> None:
    logger.info("agent_plan", plan=plan)
