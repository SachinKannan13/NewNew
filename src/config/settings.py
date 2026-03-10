import functools
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM
    anthropic_api_key: str
    llm_model: str = "claude-sonnet-4-5"

    # Supabase
    supabase_url: str
    supabase_service_key: str

    # Web search
    web_search_api_key: Optional[str] = None

    # JWT
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # Logging
    log_level: str = "INFO"
    debug: bool = False
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Cache TTLs (hours)
    company_cache_ttl_hours: int = 4
    query_cache_ttl_hours: int = 2

    # Data export
    export_supabase_data: bool = False
    supabase_export_dir: str = "data_exports"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_version: str = "1.0.0"

    # RAG / memory
    rag_docs_path: str = "docs"

    # Security / middleware
    rate_limit_per_minute: int = 60
    redis_url: Optional[str] = None

    @field_validator("debug", mode="before")
    @classmethod
    def _coerce_debug(cls, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on", "debug", "dev", "development"}:
                return True
            if lowered in {"0", "false", "no", "off", "release", "prod", "production"}:
                return False
        return value

    def get_cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]


@functools.cache
def get_settings() -> Settings:
    return Settings()
