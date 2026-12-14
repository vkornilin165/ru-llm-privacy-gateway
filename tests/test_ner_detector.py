import pytest

from app.detectors.ner_detector import SlovnetNerDetector
from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker
from app.domain.models import EntityType
from app.storage.memory import InMemoryMappingStore


@pytest.fixture(scope="module")
def ner_detector() -> SlovnetNerDetector:
    """Загружаем веса нейросети ОДИН раз на весь файл тестов, а не на каждый тест."""
    return SlovnetNerDetector()


def test_detects_russian_persons_and_orgs(ner_detector: SlovnetNerDetector) -> None:
    text = "Директор Иван Петров направил письмо в Сбербанк для Елены Соколовой."
    spans = ner_detector.detect(text)
    found = [(s.entity_type, s.text) for s in spans]

    assert (EntityType.PERSON, "Иван Петров") in found
    assert (EntityType.ORG, "Сбербанк") in found
    assert (EntityType.PERSON, "Елены Соколовой") in found

    # Проверяем, что координаты start/stop точно совпадают с текстом
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_combined_regex_and_ner_in_masker(ner_detector: SlovnetNerDetector) -> None:
    store = InMemoryMappingStore()
    # Втыкаем ОБА детектора в один PiiMasker — сам masker.py мы даже не трогали!
    masker = PiiMasker(
        detectors=[RegexDetector(), ner_detector],
        store=store,
    )

    original = (
        "Директор Иван Петров (ИНН 7707083893, почта ivan@corp.ru) "
        "подписал контракт со Сбербанком."
    )
    masked = masker.mask(original, session_id="combo-1")

    assert "Иван Петров" not in masked
    assert "7707083893" not in masked
    assert "ivan@corp.ru" not in masked
    assert "Сбербанком" not in masked

    assert "[PERSON_1]" in masked
    assert "[INN_1]" in masked
    assert "[EMAIL_1]" in masked
    assert "[ORG_1]" in masked

    restored = masker.unmask(masked, session_id="combo-1")
    assert restored == original


def test_handles_empty_input(ner_detector: SlovnetNerDetector) -> None:
    assert ner_detector.detect("") == []
    assert ner_detector.detect("   \n\t  ") == []