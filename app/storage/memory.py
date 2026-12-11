import time

from app.storage.base import SessionMapping


class InMemoryMappingStore:
    """Хранилище сессий в оперативной памяти с автоматическим сроком жизни (TTL)."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[SessionMapping, float]] = {}

    def get(self, session_id: str) -> SessionMapping:
        record = self._data.get(session_id)
        if record is None:
            return SessionMapping()

        mapping, expires_at = record
        if time.monotonic() > expires_at:
            del self._data[session_id]
            return SessionMapping()

        return mapping

    def save(self, session_id: str, mapping: SessionMapping, ttl_seconds: int = 600) -> None:
        self._data[session_id] = (mapping, time.monotonic() + ttl_seconds)

    def delete(self, session_id: str) -> None:
        self._data.pop(session_id, None)