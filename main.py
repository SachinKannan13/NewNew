import os
import sys
from datetime import datetime, timezone

# Ensure the chatbot package root is on the path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.config.settings import get_settings
from src.observability.tracing import RequestIDMiddleware
from src.security.rate_limiter import RateLimiterMiddleware
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

BUILD_VERSION = "v2.1.0-optimized"
BUILD_TIMESTAMP = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def _prewarm_cache():
    """Load known company data into cache at startup so first request is fast."""
    from src.cache.company_cache import get_company_cache
    from src.data.data_cleaner import clean_dataframe
    from src.data.schema_analyzer import analyze_schema
    from src.data.supabase_loader import get_supabase_loader

    prewarm_companies = ["Qube"]
    company_cache = get_company_cache()

    for company in prewarm_companies:
        if company_cache.get(company):
            logger.info("prewarm_skip_cached", company=company)
            continue
        try:
            logger.info("prewarm_start", company=company)
            loader = get_supabase_loader()
            raw_df = loader.fetch_company_data(company)
            df = clean_dataframe(raw_df)
            metadata = await analyze_schema(df)
            company_cache.set(company, df, metadata)
            logger.info("prewarm_complete", company=company, rows=len(df))
        except Exception as e:
            logger.warning("prewarm_failed", company=company, error=str(e))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    setup_logging()
    settings = get_settings()
    logger.info(
        "app_startup",
        build=BUILD_VERSION,
        build_ts=BUILD_TIMESTAMP,
        model=settings.llm_model,
        debug=settings.debug,
        log_level=settings.log_level,
        pipeline="optimized (2-3 LLM calls)",
    )
    await _prewarm_cache()
    yield
    logger.info("app_shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Employee Survey Insights Chatbot",
        description=(
            "AI-powered chatbot for analyzing employee survey data. "
            "Connects to Supabase, generates SQL, and uses Claude to answer questions."
        ),
        version=settings.api_version,
        lifespan=lifespan,
    )

    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(RateLimiterMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
