import re

from app.domain.masker import PiiMasker

# Проверяет, может ли строка быть незавершённым началом нашей метки:
# "[", "[P", "[PERSON", "[PERSON_", "[PERSON_1" -> True
# "[пункт", "[abc", "[PERSON_1]" -> False
PARTIAL_PLACEHOLDER_RE = re.compile(r"^\[(?:[A-Z]+(?:_\d*)?)?$")
MAX_PLACEHOLDER_LEN = 32


class StreamUnmasker:
    """
    Потоковый демаскировщик для SSE-ответов LLM.
    Удерживает незавершённые метки на стыке чанков и хранит скользящее окно
    левого контекста, чтобы согласование падежей работало даже в стриминге.
    """

    def __init__(
        self,
        masker: PiiMasker,
        session_id: str,
        context_window: int = 64,
    ) -> None:
        self._masker = masker
        self._session_id = session_id
        self._context_window = context_window
        self._pending = ""
        self._context_tail = ""

    def feed(self, chunk: str) -> str:
        """Принимает очередной чанк от LLM и возвращает безопасную часть для отправки клиенту."""
        if not chunk:
            return ""

        buffer = self._pending + chunk
        self._pending = ""

        # Ищем самую правую открывающую скобку '['
        last_bracket = buffer.rfind("[")
        if last_bracket != -1:
            tail = buffer[last_bracket:]
            if len(tail) <= MAX_PLACEHOLDER_LEN and PARTIAL_PLACEHOLDER_RE.match(tail):
                ready = buffer[:last_bracket]
                self._pending = tail
                return self._emit(ready)

        return self._emit(buffer)

    def flush(self) -> str:
        """Вызывается при завершении потока, чтобы отдать всё оставшееся в буфере."""
        if not self._pending:
            return ""
        remaining = self._pending
        self._pending = ""
        return self._emit(remaining)

    def _emit(self, text: str) -> str:
        if not text:
            return ""
        restored = self._masker.unmask(
            text,
            self._session_id,
            left_context=self._context_tail,
        )
        # Обновляем «короткую память» последними 64 символами уже восстановленного текста
        self._context_tail = (self._context_tail + restored)[-self._context_window :]
        return restored