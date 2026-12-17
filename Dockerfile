FROM python:3.12-slim

# 1. Не плодим .pyc файлы и выводим логи Python в консоль сразу, без буферизации
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 2. Копируем паспорт проекта и исходники приложения
COPY pyproject.toml ./
COPY app ./app

# 3. Устанавливаем зависимости без кэша pip (экономим место в образе)
RUN pip install --no-cache-dir .

# 4. Скачиваем веса нейросетей Navec и Slovnet один раз на этапе сборки образа,
#    чтобы контейнер стартовал мгновенно и работал даже без доступа к зеркалу моделей
RUN python -c "from app.detectors.ner_detector import SlovnetNerDetector; SlovnetNerDetector()"

EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]