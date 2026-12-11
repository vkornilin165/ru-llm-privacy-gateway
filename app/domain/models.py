from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class EntityType(str, Enum):
    INN = "INN"
    SNILS = "SNILS"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    PERSON = "PERSON"
    ORG = "ORG"


@dataclass(frozen=True)
class PiiSpan:
    """Найденный фрагмент ПДн с точными координатами в исходном тексте."""

    start: int
    end: int
    entity_type: EntityType
    text: str
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Некорректные границы спана: [{self.start}, {self.end})")


class BaseDetector(Protocol):
    """Контракт любого детектора ПДн (Regex, NER, локальная SLM)."""

    def detect(self, text: str) -> list[PiiSpan]:
        ...