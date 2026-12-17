import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.schemas import ChatCompletionRequest
from app.config import Settings
from app.detectors.ner_detector import SlovnetNerDetector
from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker
from app.domain.streaming import StreamUnmasker
from app.storage.base import MappingStore
from app.storage.memory import InMemoryMappingStore
from app.storage.redis_store import RedisMappingStore


def _mask_messages(
    masker: PiiMasker,
    messages: list[dict[str, Any]],
    session_id: str,
) -> list[dict[str, Any]]:
    """Маскирует текст каждого сообщения истории (выполняется в отдельном потоке)."""
    masked_messages: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and content:
            masked_messages.append({**msg, "content": masker.mask(content, session_id)})
        else:
            masked_messages.append(msg)
    return masked_messages


def _unmask_completion(
    masker: PiiMasker,
    data: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Восстанавливает ПДн в обычном (не потоковом) ответе OpenAI."""
    choices = data.get("choices")
    if not isinstance(choices, list):
        return data

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            message["content"] = masker.unmask(message["content"], session_id)
    return data


def _make_sse_chunk(chunk_id: str, content: str) -> str:
    """Формирует одну строку SSE в точном формате OpenAI chat.completion.chunk."""
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    masker: PiiMasker | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """
    Фабрика приложения (App Factory).
    Позволяет в тестах подменять masker и сетевой транспорт без хаков и реального интернета.
    """
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        redis_store: RedisMappingStore | None = None

        # 1. Инициализируем детекторы и выбираем хранилище (Redis или InMemory)
        if masker is not None:
            app_instance.state.masker = masker
        else:
            detectors = [RegexDetector(), SlovnetNerDetector()]
            store: MappingStore
            if cfg.redis_url:
                redis_store = RedisMappingStore.from_url(cfg.redis_url)
                store = redis_store
            else:
                store = InMemoryMappingStore()

            app_instance.state.masker = PiiMasker(
                detectors=detectors,
                store=store,
                ttl_seconds=cfg.session_ttl_seconds,
            )

        # 2. Создаём ОДИН общий пул TCP-соединений на весь сервер (connection pooling)
        client = httpx.AsyncClient(
            base_url=cfg.upstream_base_url,
            timeout=httpx.Timeout(cfg.upstream_timeout_seconds),
            transport=upstream_transport,
        )
        app_instance.state.http_client = client
        try:
            yield
        finally:
            # 3. Корректно закрываем HTTP и Redis соединения при остановке сервера
            await client.aclose()
            if redis_store is not None:
                redis_store.close()

    app_instance = FastAPI(
        title="RU LLM Privacy Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app_instance.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app_instance.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
        authorization: str | None = Header(default=None),
    ) -> Any:
        session_id = x_session_id or str(uuid4())
        active_masker: PiiMasker = request.app.state.masker
        client: httpx.AsyncClient = request.app.state.http_client

        # Выносим CPU-тяжёлое маскирование (Slovnet + pymorphy3) из Event Loop в поток
        outgoing_payload = payload.model_dump(exclude_none=True)
        outgoing_payload["messages"] = await asyncio.to_thread(
            _mask_messages,
            active_masker,
            outgoing_payload["messages"],
            session_id,
        )

        headers = {"Content-Type": "application/json"}
        if cfg.upstream_api_key:
            headers["Authorization"] = f"Bearer {cfg.upstream_api_key}"
        elif authorization:
            headers["Authorization"] = authorization

        # Ветка 1: обычный (не потоковый) запрос
        if not payload.stream:
            try:
                upstream_resp = await client.post(
                    "/v1/chat/completions",
                    json=outgoing_payload,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail="Upstream LLM unavailable") from exc

            if upstream_resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Upstream LLM returned status {upstream_resp.status_code}",
                )

            data = upstream_resp.json()
            restored = await asyncio.to_thread(_unmask_completion, active_masker, data, session_id)
            return JSONResponse(content=restored, headers={"X-Session-ID": session_id})

        # Ветка 2: потоковый SSE-стриминг
        upstream_req = client.build_request(
            "POST",
            "/v1/chat/completions",
            json=outgoing_payload,
            headers=headers,
        )
        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Upstream LLM unavailable") from exc

        if upstream_resp.status_code >= 400:
            await upstream_resp.aclose()
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM returned status {upstream_resp.status_code}",
            )

        async def sse_generator() -> AsyncIterator[str]:
            stream_unmasker = StreamUnmasker(active_masker, session_id=session_id)
            last_chunk_id = "chatcmpl-proxy"
            try:
                async for line in upstream_resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue

                    raw_data = line[len("data:") :].strip()
                    if raw_data == "[DONE]":
                        flushed = stream_unmasker.flush()
                        if flushed:
                            yield _make_sse_chunk(last_chunk_id, flushed)
                        yield "data: [DONE]\n\n"
                        break

                    try:
                        event = json.loads(raw_data)
                    except json.JSONDecodeError:
                        yield f"{line}\n\n"
                        continue

                    if isinstance(event, dict) and "id" in event:
                        last_chunk_id = str(event["id"])

                    choices = event.get("choices") or []
                    has_finish = any(
                        isinstance(c, dict) and c.get("finish_reason") is not None
                        for c in choices
                    )

                    skip_empty_delta = False
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        content = delta.get("content")
                        if isinstance(content, str):
                            restored_piece = stream_unmasker.feed(content)
                            if restored_piece == "" and not has_finish:
                                skip_empty_delta = True
                            else:
                                delta["content"] = restored_piece

                    if has_finish:
                        flushed = stream_unmasker.flush()
                        if flushed:
                            yield _make_sse_chunk(last_chunk_id, flushed)

                    if skip_empty_delta:
                        continue

                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={
                "X-Session-ID": session_id,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app_instance


app = create_app()