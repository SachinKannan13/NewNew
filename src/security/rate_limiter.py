import asyncio
import time
from collections import defaultdict, deque

from fastapi import status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.config.settings import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

try:
    import redis.asyncio as redis
except Exception:  # pragma: no cover
    redis = None


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """Rate limiter with Redis backend and in-memory fallback."""

    def __init__(self, app):
        super().__init__(app)
        settings = get_settings()
        self._limit = settings.rate_limit_per_minute
        self._redis_url = settings.redis_url
        self._redis = None
        self._mem: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def dispatch(self, request, call_next):
        if request.method == "OPTIONS" or request.url.path in {"/health", "/docs", "/openapi.json", "/login"}:
            return await call_next(request)

        key = self._build_key(request)
        allowed = await self._allow(key)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Please retry later."},
            )

        return await call_next(request)

    def _build_key(self, request) -> str:
        user = getattr(request.state, "user_id", None)
        client = request.client.host if request.client else "unknown"
        return f"{user or 'anon'}:{client}"

    async def _allow(self, key: str) -> bool:
        if redis and self._redis_url:
            try:
                if self._redis is None:
                    self._redis = redis.from_url(self._redis_url, decode_responses=True)
                minute = int(time.time() // 60)
                rkey = f"rl:{key}:{minute}"
                count = await self._redis.incr(rkey)
                if count == 1:
                    await self._redis.expire(rkey, 65)
                return int(count) <= self._limit
            except Exception as e:  # fallback to memory
                logger.warning("rate_limit_redis_fallback", error=str(e))

        now = time.time()
        window_start = now - 60.0
        async with self._lock:
            q = self._mem[key]
            while q and q[0] < window_start:
                q.popleft()
            if len(q) >= self._limit:
                return False
            q.append(now)
        return True
