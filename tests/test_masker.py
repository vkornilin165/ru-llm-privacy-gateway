import time

from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker, resolve_overlaps
from app.domain.models import EntityType, PiiSpan
from app.storage.memory import InMemoryMappingStore


def test_mask_and_unmask_roundtrip() -> None:
    store = InMemoryMappingStore()
    masker = PiiMasker(detectors=[RegexDetector()], store=store)

    original = (
        "Проверьте контрагента с ИНН 7707083893. "
        "Связь: +7 (916) 231-08-46 или ivan@company.ru. "
        "Дубль телефона: +7 (916) 231-08-46."
    )
    masked = masker.mask(original, session_id="chat-1")

    assert "7707083893" not in masked
    assert "+7 (916) 231-08-46" not in masked
    assert "ivan@company.ru" not in masked
    # Повторный телефон обязан получить ту же метку [PHONE_1]
    assert masked.count("[PHONE_1]") == 2
    assert "[INN_1]" in masked
    assert "[EMAIL_1]" in masked

    # Имитируем ответ облачной LLM, которая использовала наши метки
    llm_reply = "Контрагент [INN_1] проверен. Ответ отправили на [EMAIL_1] и [PHONE_1]."
    restored = masker.unmask(llm_reply, session_id="chat-1")

    assert restored == (
        "Контрагент 7707083893 проверен. "
        "Ответ отправили на ivan@company.ru и +7 (916) 231-08-46."
    )


def test_session_isolation_and_ttl_expiration() -> None:
    store = InMemoryMappingStore()
    masker = PiiMasker(detectors=[RegexDetector()], store=store, ttl_seconds=1)

    masked = masker.mask("Почта a@b.ru", session_id="short-lived")
    assert masked == "Почта [EMAIL_1]"

    # Другая сессия не должна видеть чужие данные!
    assert masker.unmask("Ответ для [EMAIL_1]", session_id="other-chat") == "Ответ для [EMAIL_1]"

    # Ждём истечения TTL (1 сек)
    time.sleep(1.1)
    assert masker.unmask("Ответ для [EMAIL_1]", session_id="short-lived") == "Ответ для [EMAIL_1]"


def test_resolve_overlaps_prefers_higher_score_then_longer() -> None:
    spans = [
        PiiSpan(start=0, end=10, entity_type=EntityType.INN, text="7707083893", score=1.0),
        PiiSpan(start=0, end=12, entity_type=EntityType.ORG, text="7707083893..", score=0.8),
        PiiSpan(start=20, end=24, entity_type=EntityType.PERSON, text="Иван", score=0.9),
        PiiSpan(start=20, end=31, entity_type=EntityType.PERSON, text="Иван Петров", score=0.9),
    ]
    clean = resolve_overlaps(spans)

    assert len(clean) == 2
    assert clean[0].entity_type == EntityType.INN
    assert clean[1].text == "Иван Петров"