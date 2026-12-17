import re

from app.domain.models import BaseDetector, EntityType, PiiSpan
from app.domain.morphology import RussianMorphology, detect_target_case
from app.storage.base import MappingStore

# Группы в регулярке сразу вытаскивают тип сущности (PERSON) и номер (1)
PLACEHOLDER_RE = re.compile(r"\[([A-Z]+)_(\d+)\]")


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
    """Ядро обратимого обезличивания текста с поддержкой русской морфологии."""

    def __init__(
        self,
        detectors: list[BaseDetector],
        store: MappingStore,
        ttl_seconds: int = 600,
        morphology: RussianMorphology | None = None,
    ) -> None:
        self._detectors = detectors
        self._store = store
        self._ttl_seconds = ttl_seconds
        self._morphology = morphology or RussianMorphology()

    def mask(self, text: str, session_id: str) -> str:
        raw_spans: list[PiiSpan] = []
        for detector in self._detectors:
            raw_spans.extend(detector.detect(text))

        if not raw_spans:
            return text

        clean_spans = resolve_overlaps(raw_spans)
        mapping = self._store.get(session_id)

        replacements: list[tuple[PiiSpan, str]] = []
        for span in clean_spans:
            canonical_key, display_value = self._morphology.normalize(
                span.text,
                span.entity_type,
            )
            placeholder = mapping.get_or_create_placeholder(
                entity_type=span.entity_type,
                value=display_value,
                canonical_key=canonical_key,
            )
            replacements.append((span, placeholder))

        # Заменяем СПРАВА НАЛЕВО, чтобы не сбились координаты start/end у левых спанов
        result = text
        for span, placeholder in reversed(replacements):
            result = result[: span.start] + placeholder + result[span.end :]

        self._store.save(session_id, mapping, ttl_seconds=self._ttl_seconds)
        return result

    def unmask(self, text: str, session_id: str, left_context: str = "") -> str:
        mapping = self._store.get(session_id)
        if not mapping.placeholder_to_value:
            return text

        def _replace(match: re.Match[str]) -> str:
            placeholder = match.group(0)
            original = mapping.placeholder_to_value.get(placeholder)
            if original is None:
                return placeholder

            try:
                entity_type = EntityType(match.group(1))
            except ValueError:
                return original

            target_case = detect_target_case(left_context + text[: match.start()])
            if target_case is None:
                return original

            return self._morphology.inflect(original, target_case, entity_type)

        # Один проход по строке за O(N) с согласованием падежа по левому контексту
        return PLACEHOLDER_RE.sub(_replace, text)