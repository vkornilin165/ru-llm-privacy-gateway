import pytest

from app.detectors.regex_detector import RegexDetector, is_valid_inn, is_valid_snils
from app.domain.models import EntityType


@pytest.fixture
def detector() -> RegexDetector:
    return RegexDetector()


def test_detects_all_valid_structured_entities(detector: RegexDetector) -> None:
    text = (
        "Клиент: ИНН юрлица 7707083893, ИП ИНН 500100732259, "
        "СНИЛС 112-233-445 95, тел. +7 (916) 231-08-46 и 8-999-123-45-67, "
        "почта ivan.petrov@company.ru."
    )
    spans = detector.detect(text)
    found = [(s.entity_type, s.text) for s in spans]

    assert (EntityType.INN, "7707083893") in found
    assert (EntityType.INN, "500100732259") in found
    assert (EntityType.SNILS, "112-233-445 95") in found
    assert (EntityType.PHONE, "+7 (916) 231-08-46") in found
    assert (EntityType.PHONE, "8-999-123-45-67") in found
    assert (EntityType.EMAIL, "ivan.petrov@company.ru") in found
    assert len(spans) == 6


def test_ignores_fake_inn_and_snils_by_checksum(detector: RegexDetector) -> None:
    text = (
        "Номер заказа 1234567890, расчётный счёт 40702810900000012345, "
        "битый СНИЛС 112-233-445 00."
    )
    assert detector.detect(text) == []


def test_checksum_helpers() -> None:
    assert is_valid_inn("7707083893") is True
    assert is_valid_inn("1234567890") is False
    assert is_valid_snils("112-233-445 95") is True
    assert is_valid_snils("112-233-445 00") is False