from typing import Any

from redis import Redis

from app.storage.base import SessionMapping


class RedisMappingStore:
    """
    Продакшен-хранилище сессий в Redis с нативным автоудалением (TTL через SETEX).
    Реализует тот же протокол MappingStore, что и InMemoryMappingStore.
    """

    def __init__(self, client: Any, key_prefix: str = "pii:session:") -> None:
        self._client = client
        self._key_prefix = key_prefix

    @classmethod
    def from_url(cls, redis_url: str, key_prefix: str = "pii:session:") -> "RedisMappingStore":
        client = Redis.from_url(redis_url, decode_responses=True)
        return cls(client=client, key_prefix=key_prefix)

    def _key(self, session_id: str) -> str:
        return f"{self._key_prefix}{session_id}"

    def get(self, session_id: str) -> SessionMapping:
        raw = self._client.get(self._key(session_id))
        if raw is None:
            return SessionMapping()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return SessionMapping.from_json(raw)

    def save(self, session_id: str, mapping: SessionMapping, ttl_seconds: int = 600) -> None:
        # SETEX атомарно записывает значение И ставит таймер самоуничтожения в секундах
        self._client.setex(self._key(session_id), ttl_seconds, mapping.to_json())

    def delete(self, session_id: str) -> None:
        self._client.delete(self._key(session_id))

    def close(self) -> None:
        self._client.close()