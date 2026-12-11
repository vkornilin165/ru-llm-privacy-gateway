import re
from typing import Callable

from app.domain.models import EntityType, PiiSpan

# Компилируем регулярки один раз при загрузке файла, а не на каждом запросе
EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9_-])"
)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"
)
INN_RE = re.compile(r"(?<!\d)(\d{10}|\d{12})(?!\d)")
SNILS_RE = re.compile(r"(?<!\d)(\d{3}[-\s]\d{3}[-\s]\d{3}[\s-]\d{2})(?!\d)")


def is_valid_inn(value: str) -> bool:
    """Проверка контрольных цифр ИНН (10 цифр для юрлиц, 12 для физлиц/ИП)."""
    if not value.isdigit():
        return False
    digits = [int(ch) for ch in value]

    if len(digits) == 10:
        weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
        checksum = sum(d * w for d, w in zip(digits[:9], weights)) % 11 % 10
        return checksum == digits[9]

    if len(digits) == 12:
        w11 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        w12 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
        c11 = sum(d * w for d, w in zip(digits[:10], w11)) % 11 % 10
        c12 = sum(d * w for d, w in zip(digits[:11], w12)) % 11 % 10
        return c11 == digits[10] and c12 == digits[11]

    return False


def is_valid_snils(value: str) -> bool:
    """Проверка контрольного числа СНИЛС по алгоритму ПФР."""
    digits = re.sub(r"\D", "", value)
    if len(digits) != 11:
        return False

    # По правилам ПФР для ранних номеров <= 001-001-998 контрольное число не проверяется
    if int(digits[:9]) <= 1_001_998:
        return True

    checksum = sum(int(digits[i]) * (9 - i) for i in range(9))
    if checksum < 100:
        expected = checksum
    elif checksum in (100, 101):
        expected = 0
    else:
        expected = checksum % 101
        if expected == 100:
            expected = 0

    return expected == int(digits[9:])


class RegexDetector:
    """Быстрый детерминированный детектор шаблонных ПДн и реквизитов."""

    def __init__(self) -> None:
        self._rules: list[tuple[EntityType, re.Pattern[str], Callable[[str], bool] | None]] = [
            (EntityType.EMAIL, EMAIL_RE, None),
            (EntityType.PHONE, PHONE_RE, None),
            (EntityType.SNILS, SNILS_RE, is_valid_snils),
            (EntityType.INN, INN_RE, is_valid_inn),
        ]

    def detect(self, text: str) -> list[PiiSpan]:
        spans: list[PiiSpan] = []
        for entity_type, pattern, validator in self._rules:
            for match in pattern.finditer(text):
                raw = match.group(0)
                if validator is not None and not validator(raw):
                    continue
                spans.append(
                    PiiSpan(
                        start=match.start(),
                        end=match.end(),
                        entity_type=entity_type,
                        text=raw,
                        score=1.0,
                    )
                )
        return sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))