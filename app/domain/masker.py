import re

from app.domain.models import BaseDetector, PiiSpan
from app.storage.base import MappingStore

PLACEHOLDER_RE = re.compile(r"\[[A-Z]+_\d+\]")


def resolve_overlaps(spans: list[PiiSpan]) -> list[PiiSpan]:
    """
    Убирает пересечения между спанами от разных детекторов.
    Побеждает спан с большим score -> большей длиной -> более ранним началом.
    """
    ranked = sorted(
        spans,
        key=lambda s: (-s.score, -(s.end - s.start), s.start),
    )
    accepted: list[PiiSpan] = []
    for candidate in ranked:
        has_overlap = any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in accepted
        )
        if not has_overlap:
            accepted.append(candidate)

    return sorted(accepted, key=lambda s: s.start)


class PiiMasker:
    """Ядро обратимого обезличивания текста."""

    def __init__(
        self,
        detectors: list[BaseDetector],
        store: MappingStore,
        ttl_seconds: int = 600,
    ) -> None:
        self._detectors = detectors
        self._store = store
        self._ttl_seconds = ttl_seconds

    def mask(self, text: str, session_id: str) -> str:
        raw_spans: list[PiiSpan] = []
        for detector in self._detectors:
            raw_spans.extend(detector.detect(text))

        if not raw_spans:
            return text

        clean_spans = resolve_overlaps(raw_spans)
        mapping = self._store.get(session_id)

        # Сначала выдаём номера слева направо (чтобы первый телефон был PHONE_1, а не PHONE_2)
        replacements: list[tuple[PiiSpan, str]] = [
            (span, mapping.get_or_create_placeholder(span.entity_type, span.text))
            for span in clean_spans
        ]

        # Заменяем СПРАВА НАЛЕВО, чтобы не сбились координаты start/end у левых спанов
        result = text
        for span, placeholder in reversed(replacements):
            result = result[: span.start] + placeholder + result[span.end :]

        self._store.save(session_id, mapping, ttl_seconds=self._ttl_seconds)
        return result

    def unmask(self, text: str, session_id: str) -> str:
        mapping = self._store.get(session_id)
        if not mapping.placeholder_to_value:
            return text

        # Один проход по строке за O(N) — быстро и без риска двойной подстановки
        return PLACEHOLDER_RE.sub(
            lambda m: mapping.placeholder_to_value.get(m.group(0), m.group(0)),
            text,
        )