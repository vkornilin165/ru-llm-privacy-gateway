import json

from fastapi.testclient import TestClient

from app.domain.models import EntityType
from app.mock_llm.server import app as mock_llm_app
from app.storage.base import SessionMapping
from app.storage.redis_store import RedisMappingStore


class FakeRedisClient:
    """Мини-заглушка Redis для быстрых юнит-тестов без поднятого Docker-контейнера."""

    def __init__(self) -> None:
        self.data: dict[str, tuple[str, int]] = {}
        self.closed = False

    def get(self, key: str) -> str | None:
        record = self.data.get(key)
        return record[0] if record else None

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.data[key] = (value, ttl)

    def delete(self, key: str) -> None:
        self.data.pop(key, None)

    def close(self) -> None:
        self.closed = True


def test_redis_store_saves_with_prefix_and_ttl_and_restores_mapping() -> None:
    fake = FakeRedisClient()
    store = RedisMappingStore(client=fake, key_prefix="pii:session:")

    mapping = SessionMapping()
    tag = mapping.get_or_create_placeholder(
        EntityType.PERSON,
        value="Иван Петров",
        canonical_key="иван петров",
    )
    assert tag == "[PERSON_1]"

    store.save("chat-99", mapping, ttl_seconds=300)

    # Проверяем префикс ключа и переданный TTL в SETEX
    assert "pii:session:chat-99" in fake.data
    raw_json, ttl = fake.data["pii:session:chat-99"]
    assert ttl == 300
    assert "Иван Петров" in raw_json

    loaded = store.get("chat-99")
    assert loaded == mapping

    store.delete("chat-99")
    assert store.get("chat-99") == SessionMapping()

    store.close()
    assert fake.closed is True


def test_mock_llm_non_streaming_and_streaming() -> None:
    with TestClient(mock_llm_app) as client:
        assert client.get("/health").status_code == 200

        # 1. Обычный JSON-режим
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-gpt",
                "messages": [{"role": "user", "content": "Проверьте [PERSON_1] и [INN_1]"}],
            },
        )
        assert resp.status_code == 200
        content = resp.json()["choices"][0]["message"]["content"]
        assert "[PERSON_1]" in content
        assert "[INN_1]" in content

        # 2. Потоковый SSE-режим (с разбиением на мелкие чанки)
        pieces: list[str] = []
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mock-gpt",
                "stream": True,
                "messages": [{"role": "user", "content": "Проверьте [PERSON_1]"}],
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            for line in stream_resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[len("data:") :].strip()
                if raw == "[DONE]":
                    break
                event = json.loads(raw)
                delta_text = event["choices"][0]["delta"].get("content")
                if delta_text:
                    pieces.append(delta_text)

        # Чанков должно быть много (текст порезан по 5 символов)
        assert len(pieces) > 5
        assert "[PERSON_1]" in "".join(pieces)