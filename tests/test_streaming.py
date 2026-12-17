from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker
from app.domain.models import EntityType, PiiSpan
from app.domain.streaming import StreamUnmasker
from app.storage.memory import InMemoryMappingStore


class StaticPersonDetector:
    """Лёгкая тестовая заглушка (Stub) вместо нейросети, реализующая протокол BaseDetector."""

    def __init__(self, name: str) -> None:
        self._name = name

    def detect(self, text: str) -> list[PiiSpan]:
        idx = text.find(self._name)
        if idx == -1:
            return []
        return [
            PiiSpan(
                start=idx,
                end=idx + len(self._name),
                entity_type=EntityType.PERSON,
                text=self._name,
                score=0.9,
            )
        ]


def _make_seeded_masker(session_id: str) -> PiiMasker:
    """Создаёт masker и заранее регистрирует Ивана Петрова и ИНН в сессии."""
    masker = PiiMasker(
        detectors=[RegexDetector(), StaticPersonDetector("Иван Петров")],
        store=InMemoryMappingStore(),
    )
    masker.mask("Иван Петров, ИНН 7707083893", session_id=session_id)
    return masker


def test_stream_unmasks_character_by_character_with_russian_cases() -> None:
    """Самый жёсткий тест: каждый символ ответа LLM приходит отдельным чанком."""
    masker = _make_seeded_masker("s1")
    stream = StreamUnmasker(masker, session_id="s1")

    llm_text = "Ответьте [PERSON_1] и созвонитесь с [PERSON_1] по ИНН [INN_1]."
    chunks = list(llm_text)  # ['О', 'т', 'в', ..., '[', 'P', 'E', 'R', ...]

    output = "".join(stream.feed(ch) for ch in chunks) + stream.flush()
    assert output == "Ответьте Ивану Петрову и созвонитесь с Иваном Петровым по ИНН 7707083893."


def test_stream_does_not_buffer_regular_brackets() -> None:
    """Обычные скобки в тексте (Markdown, массивы, русский текст) улетают без задержки."""
    masker = _make_seeded_masker("s2")
    stream = StreamUnmasker(masker, session_id="s2")

    assert stream.feed("Смотри [пункт 1] и массив a[0]") == "Смотри [пункт 1] и массив a[0]"
    assert stream.flush() == ""


def test_stream_flushes_unclosed_tag_at_eof() -> None:
    """Если поток оборвался на недописанной метке, flush() не теряет хвост."""
    masker = _make_seeded_masker("s3")
    stream = StreamUnmasker(masker, session_id="s3")

    assert stream.feed("Незаконченный ответ [PER") == "Незаконченный ответ "
    assert stream.flush() == "[PER"


def test_stream_handles_double_bracket_and_long_fake_prefix() -> None:
    """Двойная скобка [[PERSON_1] и длинный мусор [AAAA... не ломают буфер."""
    masker = _make_seeded_masker("s4")
    stream = StreamUnmasker(masker, session_id="s4")

    out = "".join(stream.feed(c) for c in ["[", "[", "PERSON_1]"]) + stream.flush()
    assert out == "[Иван Петров"

    long_garbage = "[" + "A" * 40
    assert stream.feed(long_garbage) == long_garbage