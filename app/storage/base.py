import json
from dataclasses import dataclass, field
from typing import Protocol

from app.domain.models import EntityType


@dataclass
class SessionMapping:
    """Двусторонняя таблица замен в рамках одной сессии."""

    placeholder_to_value: dict[str, str] = field(default_factory=dict)
    value_to_placeholder: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)

    def get_or_create_placeholder(
        self,
        entity_type: EntityType,
        value: str,
        canonical_key: str | None = None,
    ) -> str:
        """Возвращает существующую метку по каноническому ключу или создаёт новую."""
        lookup_key = canonical_key if canonical_key is not None else value
        existing = self.value_to_placeholder.get(lookup_key)
        if existing is not None:
            return existing

        prefix = entity_type.value
        next_num = self.counters.get(prefix, 0) + 1
        self.counters[prefix] = next_num

        placeholder = f"[{prefix}_{next_num}]"
        self.value_to_placeholder[lookup_key] = placeholder
        self.placeholder_to_value[placeholder] = value
        return placeholder

    def to_json(self) -> str:
        """Сериализует таблицу замен в JSON-строку для хранения в Redis."""
        return json.dumps(
            {
                "placeholder_to_value": self.placeholder_to_value,
                "value_to_placeholder": self.value_to_placeholder,
                "counters": self.counters,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> "SessionMapping":
        """Восстанавливает объект SessionMapping из JSON-строки."""
        data = json.loads(raw)
        return cls(
            placeholder_to_value=dict(data.get("placeholder_to_value", {})),
            value_to_placeholder=dict(data.get("value_to_placeholder", {})),
            counters=dict(data.get("counters", {})),
        )


class MappingStore(Protocol):
    """Контракт хранилища маппингов (в памяти или в Redis)."""

    def get(self, session_id: str) -> SessionMapping:
        ...

    def save(self, session_id: str, mapping: SessionMapping, ttl_seconds: int = 600) -> None:
        ...

    def delete(self, session_id: str) -> None:
        ...