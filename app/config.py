import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Настройки шлюза, загружаемые из переменных окружения."""

    upstream_base_url: str = "http://localhost:8001"
    upstream_api_key: str = ""
    upstream_timeout_seconds: float = 60.0
    session_ttl_seconds: int = 600
    redis_url: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            upstream_base_url=os.getenv("UPSTREAM_BASE_URL", "http://localhost:8001").rstrip("/"),
            upstream_api_key=os.getenv("UPSTREAM_API_KEY", ""),
            upstream_timeout_seconds=float(os.getenv("UPSTREAM_TIMEOUT_SECONDS", "60.0")),
            session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "600")),
            redis_url=os.getenv("REDIS_URL", "").strip(),
        )