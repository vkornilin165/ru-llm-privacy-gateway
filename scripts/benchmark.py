import statistics
import time

from app.detectors.ner_detector import SlovnetNerDetector
from app.detectors.regex_detector import RegexDetector
from app.domain.masker import PiiMasker
from app.domain.streaming import StreamUnmasker
from app.storage.memory import InMemoryMappingStore

SAMPLE_DOC = (
    "Добрый день! Директор Иван Петров (ИНН 7707083893, тел. +7 (916) 231-08-46, "
    "почта ivan.petrov@company.ru) согласовал договор со Сбербанком. "
    "Прошу отправить копию Елене Соколовой (СНИЛС 112-233-445 95, ИП ИНН 500100732259) "
    "и уточнить у Ивана Петрова сроки оплаты по заказу 1234567890. "
    "Контакт для связи с Иваном Петровым: 8-999-123-45-67."
)

SAMPLE_LLM_REPLY = (
    "Договор со [ORG_1] проверен. Направьте финальную версию [PERSON_2] "
    "и созвонитесь с [PERSON_1] по номеру [PHONE_1] или почте [EMAIL_1]. "
    "Реквизиты [INN_1], [INN_2] и [SNILS_1] учтены, заказ 1234567890 без изменений."
)


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * pct))
    return ordered[idx]


def main() -> None:
    print("Загружаем детекторы (Regex + Slovnet NER + pymorphy3)...")
    load_start = time.perf_counter()
    detectors = [RegexDetector(), SlovnetNerDetector()]
    masker = PiiMasker(detectors=detectors, store=InMemoryMappingStore())
    load_ms = (time.perf_counter() - load_start) * 1000
    print(f"Время холодной загрузки моделей: {load_ms:.1f} ms\n")

    # 1. Прогрев (warmup): первый вызов инициализирует внутренние кэши pymorphy3
    masked = masker.mask(SAMPLE_DOC, session_id="warmup")
    restored = masker.unmask(SAMPLE_LLM_REPLY, session_id="warmup")

    print("=== ПРИМЕР РАБОТЫ ===")
    print(f"ДО (сотрудник):   {SAMPLE_DOC}\n")
    print(f"В ОБЛАКО (LLM):   {masked}\n")
    print(f"ОТВЕТ ОБЛАКА:     {SAMPLE_LLM_REPLY}\n")
    print(f"ПОСЛЕ (клиенту):  {restored}\n")

    # 2. Замеряем скорость маскирования и демаскирования на 50 прогонах
    iterations = 50
    mask_times_ms: list[float] = []
    unmask_times_ms: list[float] = []
    stream_times_ms: list[float] = []

    for i in range(iterations):
        sid = f"bench-{i}"

        t0 = time.perf_counter()
        masker.mask(SAMPLE_DOC, session_id=sid)
        mask_times_ms.append((time.perf_counter() - t0) * 1000)

        t1 = time.perf_counter()
        masker.unmask(SAMPLE_LLM_REPLY, session_id=sid)
        unmask_times_ms.append((time.perf_counter() - t1) * 1000)

        # Эмулируем жёсткий SSE-стрим чанками по 4 символа
        t2 = time.perf_counter()
        stream = StreamUnmasker(masker, session_id=sid)
        for pos in range(0, len(SAMPLE_LLM_REPLY), 4):
            stream.feed(SAMPLE_LLM_REPLY[pos : pos + 4])
        stream.flush()
        stream_times_ms.append((time.perf_counter() - t2) * 1000)

    print(f"=== ЗАМЕРЫ ЗАДЕРЖЕК ({iterations} прогонов, длина текста {len(SAMPLE_DOC)} симв.) ===")
    print(
        f"mask()   : median (p50) = {statistics.median(mask_times_ms):.2f} ms | "
        f"p95 = {percentile(mask_times_ms, 0.95):.2f} ms"
    )
    print(
        f"unmask() : median (p50) = {statistics.median(unmask_times_ms):.2f} ms | "
        f"p95 = {percentile(unmask_times_ms, 0.95):.2f} ms"
    )
    print(
        f"SSE stream: median (p50) = {statistics.median(stream_times_ms):.2f} ms | "
        f"p95 = {percentile(stream_times_ms, 0.95):.2f} ms"
    )


if __name__ == "__main__":
    main()