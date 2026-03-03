import os
from typing import Any

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from supabase import Client, create_client
from src.config.settings import get_settings


_settings = get_settings()
SUPABASE_URL = _settings.supabase_url
SUPABASE_KEY = _settings.supabase_service_key or os.getenv("SUPABASE_KEY")
JWT_SECRET = _settings.jwt_secret
JWT_ALGORITHM = _settings.jwt_algorithm

security = HTTPBearer()
_supabase: Client | None = (
    create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None
)


def _require_auth_config() -> None:
    if not _supabase:
        raise HTTPException(status_code=500, detail="Supabase auth config is missing.")
    if not JWT_SECRET:
        raise HTTPException(status_code=500, detail="JWT auth config is missing.")


def authenticate_user(employee_code: str, password: str, company: str) -> str:
    try:
        import bcrypt
        import jwt
    except Exception:
        raise HTTPException(status_code=500, detail="Auth dependencies are not installed.")

    _require_auth_config()

    assert _supabase is not None
    res = None
    last_error: Exception | None = None
    for table_name in ("credentials", "Credentials"):
        try:
            res = (
                _supabase.table(table_name)
                .select("*")
                .eq("username", employee_code)
                .eq("company", company)
                .limit(1)
                .execute()
            )
            if res.data:
                break
        except Exception as exc:
            last_error = exc
            continue

    if res is None and last_error is not None:
        raise HTTPException(status_code=500, detail="Credentials table is not accessible.")

    if not res.data:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    user: dict[str, Any] = res.data[0]
    stored_hash = str(user.get("password_hash", "") or "")
    stored_plain = str(user.get("password", "") or "")
    if stored_hash:
        if not bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid credentials")
    elif stored_plain:
        if stored_plain != password:
            raise HTTPException(status_code=401, detail="Invalid credentials")
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = jwt.encode(
        {
            "sub": str(user.get("username", employee_code)),
            "company": str(user.get("company", company)),
            "role": str(user.get("role", "employee")).lower(),
        },
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )
    return token


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> dict[str, Any]:
    try:
        import jwt
    except Exception:
        raise HTTPException(status_code=500, detail="Auth dependencies are not installed.")

    _require_auth_config()
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        if not payload.get("company") or not payload.get("sub"):
            raise HTTPException(status_code=401, detail="Invalid token")
        return payload
    except HTTPException:
        raise
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")
