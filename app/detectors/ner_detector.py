from pathlib import Path
from urllib.request import urlretrieve

from navec import Navec
from slovnet import NER

from app.domain.models import EntityType, PiiSpan

DEFAULT_MODELS_DIR = Path(".models")

NAVEC_FILENAME = "navec_news_v1_1B_250K_300d_100q.tar"
NER_FILENAME = "slovnet_ner_news_v1.tar"

# Официальные зеркала проекта Natasha в Yandex Cloud Object Storage
NAVEC_URL = f"https://storage.yandexcloud.net/natasha-navec/packs/{NAVEC_FILENAME}"
NER_URL = f"https://storage.yandexcloud.net/natasha-slovnet/packs/{NER_FILENAME}"

# Преобразуем метки модели Slovnet в наш внутренний справочник EntityType.
# Локации (LOC — города/страны) осознанно не маскируем: скрытие "в Москве" или "в РФ"
# часто ломает юридический и налоговый контекст ответа LLM.
SLOVNET_TO_ENTITY: dict[str, EntityType] = {
    "PER": EntityType.PERSON,
    "ORG": EntityType.ORG,
}


def _ensure_model_file(url: str, target_path: Path) -> Path:
    """Скачивает файл весов модели один раз, если его ещё нет на диске."""
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp")
    urlretrieve(url, tmp_path)
    tmp_path.replace(target_path)
    return target_path


class SlovnetNerDetector:
    """Нейросетевой детектор ФИО и организаций (движок Natasha / Slovnet на CPU)."""

    def __init__(self, models_dir: Path = DEFAULT_MODELS_DIR, score: float = 0.85) -> None:
        navec_path = _ensure_model_file(NAVEC_URL, models_dir / NAVEC_FILENAME)
        ner_path = _ensure_model_file(NER_URL, models_dir / NER_FILENAME)

        navec = Navec.load(str(navec_path))
        self._ner = NER.load(str(ner_path))
        self._ner.navec(navec)
        self._score = score

    def detect(self, text: str) -> list[PiiSpan]:
        if not text or not text.strip():
            return []

        markup = self._ner(text)
        spans: list[PiiSpan] = []

        for span in markup.spans or []:
            entity_type = SLOVNET_TO_ENTITY.get(span.type)
            if entity_type is None:
                continue

            raw = markup.text[span.start : span.stop]
            if not raw.strip():
                continue

            spans.append(
                PiiSpan(
                    start=span.start,
                    end=span.stop,
                    entity_type=entity_type,
                    text=raw,
                    score=self._score,
                )
            )

        return sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))