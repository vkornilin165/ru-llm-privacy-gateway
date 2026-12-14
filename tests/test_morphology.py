import pytest

from app.detectors.ner_detector import SlovnetNerDetector
from app.domain.masker import PiiMasker
from app.domain.models import EntityType
from app.domain.morphology import RussianMorphology
from app.storage.memory import InMemoryMappingStore


@pytest.fixture(scope="module")
def morph() -> RussianMorphology:
    return RussianMorphology()


@pytest.fixture(scope="module")
def ner_detector() -> SlovnetNerDetector:
    return SlovnetNerDetector()


def test_normalizes_masculine_and_feminine_names(morph: RussianMorphology) -> None:
    assert morph.normalize("Ивану Петрову", EntityType.PERSON) == ("иван петров", "Иван Петров")
    assert morph.normalize("Иваном Петровым", EntityType.PERSON) == ("иван петров", "Иван Петров")
    assert morph.normalize("Елены Соколовой", EntityType.PERSON) == (
        "елена соколова",
        "Елена Соколова",
    )
    assert morph.normalize("Сбербанком", EntityType.ORG) == ("сбербанк", "Сбербанк")


def test_skips_quoted_and_abbreviated_orgs(morph: RussianMorphology) -> None:
    assert morph.normalize('ООО "Ромашка"', EntityType.ORG) == ('ооо "ромашка"', 'ООО "Ромашка"')
    assert morph.inflect('ООО "Ромашка"', "ablt", EntityType.ORG) == 'ООО "Ромашка"'


def test_inflects_person_and_org_cases(morph: RussianMorphology) -> None:
    assert morph.inflect("Иван Петров", "datv", EntityType.PERSON) == "Ивану Петрову"
    assert morph.inflect("Иван Петров", "ablt", EntityType.PERSON) == "Иваном Петровым"
    assert morph.inflect("Елена Соколова", "gent", EntityType.PERSON) == "Елены Соколовой"
    assert morph.inflect("Сбербанк", "ablt", EntityType.ORG) == "Сбербанком"


def test_same_person_in_different_cases_gets_single_placeholder(
    ner_detector: SlovnetNerDetector,
) -> None:
    masker = PiiMasker(detectors=[ner_detector], store=InMemoryMappingStore())

    original = "Иван Петров прислал отчёт. Ответьте Ивану Петрову и согласуйте с Иваном Петровым."
    masked = masker.mask(original, session_id="cases-1")

    assert masked == "[PERSON_1] прислал отчёт. Ответьте [PERSON_1] и согласуйте с [PERSON_1]."

    # Имитируем ответ облачной LLM в разных падежах
    llm_reply = "Я проверил отчёт для [PERSON_1]. Передайте правки [PERSON_1] и созвонитесь с [PERSON_1]."
    restored = masker.unmask(llm_reply, session_id="cases-1")

    assert (
        restored
        == "Я проверил отчёт для Ивана Петрова. Передайте правки Ивану Петрову и созвонитесь с Иваном Петровым."
    )