import json

import httpx
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker
from app.domain.models import EntityType, PiiSpan
from app.storage.memory import InMemoryMappingStore


class SimplePersonDetector:
    """Быстрая заглушка для API-тестов (находит указанные формы ФИО без загрузки Slovnet)."""

    def __init__(self, phrases: list[str]) -> None:
        self._phrases = phrases

    def detect(self, text: str) -> list[PiiSpan]:
        spans: list[PiiSpan] = []
        for phrase in self._phrases:
            start = 0
            while True:
                idx = text.find(phrase, start)
                if idx == -1:
                    break
                spans.append(
                    PiiSpan(
                        start=idx,
                        end=idx + len(phrase),
                        entity_type=EntityType.PERSON,
                        text=phrase,
                        score=0.9,
                    )
                )
                start = idx + len(phrase)
        return spans


def _make_test_masker() -> PiiMasker:
    return PiiMasker(
        detectors=[
            RegexDetector(),
            SimplePersonDetector(["Ивана Петрова", "Иваном Петровым", "Иван Петров"]),
        ],
        store=InMemoryMappingStore(),
    )


def test_health_endpoint() -> None:
    app = create_app(masker=_make_test_masker())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_non_streaming_proxy_masks_request_and_unmasks_response() -> None:
    captured_upstream_body: dict = {}

    def mock_cloud_llm(request: httpx.Request) -> httpx.Response:
        nonlocal captured_upstream_body
        captured_upstream_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-test-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Отчёт для [PERSON_1] (ИНН [INN_1]) готов. Созвонитесь с [PERSON_1].",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    app = create_app(
        settings=Settings(upstream_base_url="http://mock-llm"),
        masker=_make_test_masker(),
        upstream_transport=httpx.MockTransport(mock_cloud_llm),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"X-Session-ID": "sess-42"},
            json={
                "model": "gpt-4o-mini",
                "temperature": 0.2,
                "messages": [
                    {
                        "role": "user",
                        "content": "Проверьте Ивана Петрова (ИНН 7707083893) и свяжитесь с Иваном Петровым.",
                    }
                ],
            },
        )

    assert resp.status_code == 200
    assert resp.headers["X-Session-ID"] == "sess-42"

    # 1. Главное доказательство безопасности: в "облако" НЕ утекло ни одно ПДн!
    sent_text = captured_upstream_body["messages"][0]["content"]
    assert "Ивана Петрова" not in sent_text
    assert "Иваном Петровым" not in sent_text
    assert "7707083893" not in sent_text
    assert sent_text == "Проверьте [PERSON_1] (ИНН [INN_1]) и свяжитесь с [PERSON_1]."
    # Дополнительный параметр OpenAI прошёл сквозь прокси без потерь
    assert captured_upstream_body["temperature"] == 0.2

    # 2. Клиент получил полностью восстановленный текст с правильными русскими падежами!
    reply = resp.json()["choices"][0]["message"]["content"]
    assert reply == "Отчёт для Ивана Петрова (ИНН 7707083893) готов. Созвонитесь с Иваном Петровым."


def test_streaming_proxy_handles_split_placeholders_and_cases() -> None:
    def mock_streaming_llm(request: httpx.Request) -> httpx.Response:
        pieces = [
            "Ответьте ",
            "[PER",
            "SON_",
            "1] и созвонитесь с [PER",
            "SON_1] по ИНН [INN",
            "_1].",
        ]
        sse_lines = []
        for piece in pieces:
            chunk = {
                "id": "chatcmpl-stream-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            sse_lines.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
        sse_lines.append(
            'data: {"id": "chatcmpl-stream-1", "object": "chat.completion.chunk", '
            '"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\n'
        )
        sse_lines.append("data: [DONE]\n\n")

        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content="".join(sse_lines).encode("utf-8"),
        )

    app = create_app(
        settings=Settings(upstream_base_url="http://mock-llm"),
        masker=_make_test_masker(),
        upstream_transport=httpx.MockTransport(mock_streaming_llm),
    )

    assembled_pieces: list[str] = []
    saw_done = False

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Иван Петров, ИНН 7707083893"}],
            },
        ) as resp:
            assert resp.status_code == 200
            assert "X-Session-ID" in resp.headers
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[len("data:") :].strip()
                if raw == "[DONE]":
                    saw_done = True
                    break
                event = json.loads(raw)
                piece = event["choices"][0]["delta"].get("content")
                if piece:
                    assembled_pieces.append(piece)

    assert saw_done is True
    assert "".join(assembled_pieces) == (
        "Ответьте Ивану Петрову и созвонитесь с Иваном Петровым по ИНН 7707083893."
    )


def test_upstream_failure_returns_502_without_leaking_pii() -> None:
    def failing_llm(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=500, text="Internal error")

    app = create_app(
        settings=Settings(upstream_base_url="http://mock-llm"),
        masker=_make_test_masker(),
        upstream_transport=httpx.MockTransport(failing_llm),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Секрет: Иван Петров, 7707083893"}],
            },
        )

    assert resp.status_code == 502
    assert "Иван Петров" not in resp.text
    assert "7707083893" not in resp.text