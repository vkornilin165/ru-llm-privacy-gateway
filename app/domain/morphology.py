import re
from functools import lru_cache
from typing import Any

from pymorphy3 import MorphAnalyzer

from app.domain.models import EntityType

# Делим строку на русские слова и всё остальное (пробелы, дефисы, знаки), чтобы сохранить формат
TOKEN_RE = re.compile(r"[А-ЯЁа-яё]+|[^А-ЯЁа-яё]+")
CYRILLIC_WORD_RE = re.compile(r"^[А-ЯЁа-яё]+$")
CLAUSE_TAIL_RE = re.compile(r"(?:([А-ЯЁа-яё-]+)\s+)?([А-ЯЁа-яё-]+)\s*$")
CLAUSE_BOUNDARY_RE = re.compile(r"[.,!?;:\n()\"«»]")

# Сущности, которые вообще имеют смысл для склонения в русском языке
INFLECTABLE_TYPES = {EntityType.PERSON, EntityType.ORG}

# Однозначные предлоги -> код падежа OpenCorpora (формат pymorphy3)
PREPOSITION_TO_CASE: dict[str, str] = {
    # Родительный (кого? чего?)
    "для": "gent",
    "от": "gent",
    "у": "gent",
    "из": "gent",
    "без": "gent",
    "до": "gent",
    "после": "gent",
    "кроме": "gent",
    "вместо": "gent",
    # Дательный (кому? чему?)
    "к": "datv",
    "ко": "datv",
    "благодаря": "datv",
    "согласно": "datv",
    # Творительный (кем? чем?)
    "с": "ablt",
    "со": "ablt",
    "перед": "ablt",
    "между": "ablt",
    "над": "ablt",
    # Предложный (о ком? о чём?)
    "о": "loct",
    "об": "loct",
    "обо": "loct",
    "при": "loct",
}

# Частые деловые глаголы, требующие дательного падежа (кому?)
VERB_TO_CASE: dict[str, str] = {
    "ответьте": "datv",
    "ответить": "datv",
    "напишите": "datv",
    "написать": "datv",
    "передайте": "datv",
    "передать": "datv",
    "отправьте": "datv",
    "отправить": "datv",
    "направьте": "datv",
    "направить": "datv",
    "сообщите": "datv",
    "сообщить": "datv",
    "позвоните": "datv",
    "позвонить": "datv",
    "пришлите": "datv",
    "прислать": "datv",
}

# Слова-барьеры: если такое слово стоит между глаголом и меткой ("передайте через [PERSON_1]"),
# управление глагола на метку НЕ переносится
NON_OBJECT_BRIDGE_WORDS = {
    "в", "во", "на", "за", "про", "через", "по", "под",
    "и", "или", "но", "а", "что", "чтобы", "как", "где",
}


@lru_cache(maxsize=1)
def get_morph_analyzer() -> MorphAnalyzer:
    """Создаёт и кэширует один словарь pymorphy3 на весь процесс Python."""
    return MorphAnalyzer()


def _match_case(source: str, target: str) -> str:
    """Переносит регистр исходного слова (Заглавная / КАПС / строчные) на результат."""
    if not source or not target:
        return target
    if source.isupper():
        return target.upper()
    if source[0].isupper():
        return target[0].upper() + target[1:]
    return target


def detect_target_case(text_before: str) -> str | None:
    """Определяет нужный падеж по 1–2 словам перед плейсхолдером внутри текущей клаузы."""
    tail = CLAUSE_BOUNDARY_RE.split(text_before)[-1]
    match = CLAUSE_TAIL_RE.search(tail)
    if not match:
        return None

    prev2 = match.group(1).lower() if match.group(1) else None
    prev1 = match.group(2).lower()

    # 1. Прямое управление ближайшим словом ("для [PERSON_1]", "ответьте [PERSON_1]")
    direct = PREPOSITION_TO_CASE.get(prev1) or VERB_TO_CASE.get(prev1)
    if direct is not None:
        return direct

    # 2. Управление через прямое дополнение ("передайте правки [PERSON_1]")
    if prev2 and prev1 not in NON_OBJECT_BRIDGE_WORDS:
        return VERB_TO_CASE.get(prev2)

    return None


def _should_skip_org(text: str) -> bool:
    """Пропускаем организации с кавычками, аббревиатурами (ООО) и из нескольких слов."""
    if any(ch in text for ch in ('"', "«", "»")):
        return True
    words = [t for t in TOKEN_RE.findall(text) if CYRILLIC_WORD_RE.match(t)]
    if len(words) != 1:
        return True
    return words[0].isupper()


class RussianMorphology:
    """Нормализация (лемматизация) и склонение русских сущностей на базе pymorphy3."""

    def __init__(self, analyzer: MorphAnalyzer | None = None) -> None:
        self._morph = analyzer or get_morph_analyzer()

    def _detect_person_gender(self, words: list[str]) -> str | None:
        """Узнаёт род по имени или отчеству, чтобы правильно разбирать фамилии."""
        for word in words:
            for parse in self._morph.parse(word):
                if ("Name" in parse.tag or "Patr" in parse.tag) and parse.tag.gender in (
                    "masc",
                    "femn",
                ):
                    return str(parse.tag.gender)
        return None

    def _choose_parse(
        self,
        word: str,
        entity_type: EntityType,
        expected_gender: str | None = None,
        prefer_nomn: bool = False,
    ) -> Any:
        parses = self._morph.parse(word)

        def rank(p: Any) -> tuple[int, int, int, int, float]:
            is_person_tag = (
                1
                if entity_type == EntityType.PERSON
                and any(tag in p.tag for tag in ("Name", "Surn", "Patr"))
                else 0
            )
            gender_match = 1 if expected_gender and p.tag.gender == expected_gender else 0
            nomn_match = 1 if prefer_nomn and p.tag.case == "nomn" else 0
            is_noun = 1 if p.tag.POS == "NOUN" else 0
            return (is_person_tag, gender_match, nomn_match, is_noun, float(p.score))

        return max(parses, key=rank)

    def normalize(self, text: str, entity_type: EntityType) -> tuple[str, str]:
        """
        Возвращает пару (canonical_key, display_form):
          - canonical_key: ключ в нижнем регистре в начальной форме ('елена соколова')
          - display_form: аккуратная базовая форма с сохранением рода и регистра ('Елена Соколова')
        """
        if entity_type not in INFLECTABLE_TYPES:
            return text, text

        if entity_type == EntityType.ORG and _should_skip_org(text):
            return text.lower(), text

        tokens = TOKEN_RE.findall(text)
        russian_words = [t for t in tokens if CYRILLIC_WORD_RE.match(t) and len(t) >= 2]
        expected_gender = (
            self._detect_person_gender(russian_words)
            if entity_type == EntityType.PERSON
            else None
        )

        normalized_tokens: list[str] = []
        for token in tokens:
            if not CYRILLIC_WORD_RE.match(token) or len(token) < 2 or token.isupper():
                normalized_tokens.append(token)
                continue

            best = self._choose_parse(token, entity_type, expected_gender=expected_gender)
            nomn = (
                best.inflect({"nomn", "sing", expected_gender})
                if expected_gender
                else None
            ) or best.inflect({"nomn", "sing"})
            lemma = nomn.word if nomn is not None else best.normal_form
            normalized_tokens.append(_match_case(token, lemma))

        display_form = "".join(normalized_tokens)
        return display_form.lower(), display_form

    def inflect(self, text: str, target_case: str, entity_type: EntityType) -> str:
        """Склоняет базовую форму сущности в нужный падеж (с безопасным откатом)."""
        if entity_type not in INFLECTABLE_TYPES:
            return text

        if entity_type == EntityType.ORG and _should_skip_org(text):
            return text

        tokens = TOKEN_RE.findall(text)
        russian_words = [t for t in tokens if CYRILLIC_WORD_RE.match(t) and len(t) >= 2]
        expected_gender = (
            self._detect_person_gender(russian_words)
            if entity_type == EntityType.PERSON
            else None
        )

        inflected_tokens: list[str] = []
        for token in tokens:
            if not CYRILLIC_WORD_RE.match(token) or len(token) < 2 or token.isupper():
                inflected_tokens.append(token)
                continue

            best = self._choose_parse(
                token,
                entity_type,
                expected_gender=expected_gender,
                prefer_nomn=True,
            )
            form = best.inflect({"sing", target_case}) or best.inflect({target_case})
            if form is None:
                inflected_tokens.append(token)
            else:
                inflected_tokens.append(_match_case(token, form.word))

        return "".join(inflected_tokens)