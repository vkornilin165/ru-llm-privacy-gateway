import asyncio
import json
import logging
import os
import re
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatCompletionRequest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [MOCK-LLM] %(message)s")
logger = logging.getLogger("mock_llm")

PLACEHOLDER_RE = re.compile(r"\[[A-Z]+_\d+\]")
CHUNK_SIZE = 5
STREAM_DELAY_SECONDS = float(os.getenv("MOCK_STREAM_DELAY", "0.02"))

app = FastAPI(title="Mock OpenAI-Compatible Cloud LLM", version="0.1.0")


def build_mock_reply(user_text: str) -> str:
    """Строит реалистичный ответ с теми же плейсхолдерами и разными русскими падежами."""
    tags = list(dict.fromkeys(PLACEHOLDER_RE.findall(user_text)))
    if not tags:
        return f"Mock-LLM получил чистый запрос без ПДн: «{user_text}»."

    person = next((t for t in tags if t.startswith("[PERSON_")), None)
    org = next((t for t in tags if t.startswith("[ORG_")), None)
    others = [t for t in tags if t not in (person, org)]

    parts = ["Запрос обработан в облаке (ПДн не получены)."]
    if person:
        parts.append(f"Рекомендую написать {person} и согласовать детали с {person}.")
    if org:
        parts.append(f"Контрагент {org} учтён в проверке.")
    if others:
        parts.append(f"Указанные реквизиты ({', '.join(others)}) зафиксированы.")
    return " ".join(parts)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mock-llm"}


@app.post("/v1/chat/completions")
async def mock_chat_completions(payload: ChatCompletionRequest) -> Any:
    user_text = ""
    for msg in reversed(payload.messages):
        if isinstance(msg.content, str) and msg.content:
            user_text = msg.content
            break

    # Логируем, что именно пришло "в облако" — для наглядной проверки отсутствия утечек
    logger.info("Received masked prompt: %s", user_text)

    reply_text = build_mock_reply(user_text)
    completion_id = f"chatcmpl-mock-{uuid4().hex[:8]}"

    if not payload.stream:
        return {
            "id": completion_id,
            "object": "chat.completion",
            "model": payload.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
        }

    async def stream_chunks() -> AsyncIterator[str]:
        # Нарочно режем ответ по 5 символов, чтобы разрывать метки [PERSON_1] между чанками
        for i in range(0, len(reply_text), CHUNK_SIZE):
            piece = reply_text[i : i + CHUNK_SIZE]
            event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if STREAM_DELAY_SECONDS > 0:
                await asyncio.sleep(STREAM_DELAY_SECONDS)

        final_event = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "model": payload.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final_event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_chunks(), media_type="text/event-stream")