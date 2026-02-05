"""
Конфигурация для Telegram RAG Bot с GigaChat и Pinecone.

Загружает переменные окружения из .env, валидирует обязательные параметры,
создаёт необходимые директории и предоставляет типизированные константы
для всех компонентов системы (бот, LLM, векторная БД, RAG, кэш, логи).
"""

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Загрузка переменных окружения из .env
load_dotenv()

# ============================================================================
# БАЗОВЫЕ ПУТИ
# ============================================================================

BASE_DIR: Path = Path(__file__).resolve().parent
"""Корневая директория проекта."""

DATA_DIR: Path = BASE_DIR / "data"
"""Директория для данных (кэш, база знаний, модели, логи RAGAS)."""

KNOWLEDGE_BASE_DIR: Path = DATA_DIR / "knowledge_base"
"""Директория с документами базы знаний для индексации."""

CACHE_DB_PATH: Path = DATA_DIR / "cache.db"
"""Путь к SQLite-базе кэша ответов."""

PCA_MODEL_PATH: Path = DATA_DIR / "pca_model.pkl"
"""Путь к сохранённой модели PCA для понижения размерности эмбеддингов."""

LOGS_DIR: Path = BASE_DIR / "logs"
"""Директория для лог-файлов."""

# Автоматическое создание необходимых директорий при импорте модуля
for directory in [DATA_DIR, KNOWLEDGE_BASE_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# TELEGRAM BOT
# ============================================================================

TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
"""Токен бота Telegram (обязательный)."""

if not TELEGRAM_BOT_TOKEN:
    raise ValueError(
        "❌ TELEGRAM_BOT_TOKEN не установлен!\n"
        "Добавьте в .env: TELEGRAM_BOT_TOKEN=your_token_here"
    )

# ============================================================================
# GIGACHAT API
# ============================================================================

GIGACHAT_AUTH_KEY: str = os.getenv("GIGACHAT_AUTH_KEY", "")
if not GIGACHAT_AUTH_KEY:
    raise ValueError(
        "❌ GIGACHAT_AUTH_KEY не установлен!\n"
        "Получите ключ на https://developers.sber.ru/studio/\n"
        "Добавьте в .env файл: GIGACHAT_AUTH_KEY=your_key_here"
    )

# RQUID - опциональный параметр, если не указан - генерируется автоматически
GIGACHAT_RQUID: str = os.getenv("GIGACHAT_RQUID", "")
if not GIGACHAT_RQUID:
    import uuid

    GIGACHAT_RQUID = str(uuid.uuid4())
    print(
        f"ℹ️  GIGACHAT_RQUID не найден в .env, сгенерирован автоматически: {GIGACHAT_RQUID}"
    )

GIGACHAT_MODEL: str = os.getenv("GIGACHAT_MODEL", "GigaChat")
GIGACHAT_BASE_URL: str = "https://gigachat.devices.sberbank.ru/api/v1"
GIGACHAT_OAUTH_URL: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"

# ============================================================================
# PINECONE
# ============================================================================

PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "").strip()
"""API-ключ Pinecone (обязательный)."""

PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
"""Регион/окружение индекса Pinecone."""

PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "prompt-ass")
"""Имя индекса в Pinecone."""

PINECONE_DIMENSION: int = 2048
"""Размерность векторов в индексе (после PCA)."""

if not PINECONE_API_KEY:
    raise ValueError(
        "❌ PINECONE_API_KEY не установлен!\n"
        "Добавьте в .env: PINECONE_API_KEY=your_api_key"
    )

# ============================================================================
# EMBEDDINGS
# ============================================================================

GIGACHAT_EMBEDDING_DIM: int = 4096
"""Исходная размерность эмбеддингов GigaChat."""

PCA_TARGET_DIM: int = 2048
"""Целевая размерность после PCA (должна совпадать с PINECONE_DIMENSION)."""

PCA_MIN_VARIANCE_RATIO: float = 0.85
"""Минимальная доля объяснённой дисперсии при подборе числа компонент PCA."""

# ============================================================================
# ОБРАБОТКА ДОКУМЕНТОВ
# ============================================================================

CHUNK_SIZE: int = 500
"""Максимальный размер чанка в символах при разбиении текста."""

CHUNK_OVERLAP: int = 100
"""Перекрытие между соседними чанками (символы)."""

MIN_CHUNK_SIZE: int = 50
"""Минимальный размер чанка; меньшие фрагменты отбрасываются или объединяются."""

SUPPORTED_FORMATS: List[str] = ["rtf", "txt"]
"""Поддерживаемые расширения файлов в базе знаний."""

# ============================================================================
# КЭШ
# ============================================================================

CACHE_TTL_HOURS: int = 24
"""Время жизни записи в кэше (часы)."""

CACHE_CLEANUP_INTERVAL_HOURS: int = 6
"""Интервал запуска очистки устаревших записей кэша (часы)."""

# ============================================================================
# КОНТЕКСТ ДИАЛОГА
# ============================================================================

MAX_CONTEXT_MESSAGES: int = int(os.getenv("MAX_CONTEXT_MESSAGES", "10"))
"""Максимальное количество последних сообщений в контексте диалога."""

CONTEXT_TIMEOUT_MINUTES: int = int(os.getenv("CONTEXT_TIMEOUT_MINUTES", "60"))
"""Таймаут неактивности (минуты), после которого контекст сбрасывается."""

# ============================================================================
# RAG
# ============================================================================

TOP_K_RETRIEVAL: int = 3
"""Количество документов/чанков, извлекаемых из векторной БД по запросу."""

MIN_SIMILARITY_SCORE: float = 0.7
"""Минимальный порог схожести для учёта чанка в контексте ответа."""

# ============================================================================
# RATE LIMITING
# ============================================================================

MAX_CONCURRENT_REQUESTS: int = 1
"""Максимум одновременных запросов к LLM/API."""

USER_REQUEST_COOLDOWN_SECONDS: int = 3
"""Минимальный интервал между запросами одного пользователя (секунды)."""

# ============================================================================
# ГОЛОС
# ============================================================================

MAX_VOICE_DURATION_SECONDS: int = 60
"""Максимальная длительность голосового сообщения (секунды)."""

VOICE_FORMAT: str = "ogg"
"""Формат голосовых сообщений Telegram."""

VOICE_SAMPLE_RATE: int = 48000
"""Частота дискретизации при обработке голоса (Гц)."""

# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").strip().upper()
"""Уровень логирования (DEBUG, INFO, WARNING, ERROR)."""

LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
"""Формат строки лога."""

LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
"""Формат даты/времени в логах."""

# ============================================================================
# RAGAS (ОЦЕНКА КАЧЕСТВА RAG)
# ============================================================================

RAGAS_ENABLED: bool = os.getenv("RAGAS_ENABLED", "True").lower() == "true"
"""Включить ли запись и оценку метрик RAGAS."""

RAGAS_LOG_PATH: Path = DATA_DIR / "ragas_metrics.jsonl"
"""Файл для записи метрик RAGAS (каждая строка — JSON)."""

RAGAS_METRICS: List[str] = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]
"""Список метрик RAGAS для вычисления."""

# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


def validate_config() -> bool:
    """
    Проверка корректности всей конфигурации.

    Returns:
        True если все настройки корректны, иначе False
    """
    errors = []

    # Проверка путей
    if not KNOWLEDGE_BASE_DIR.exists():
        errors.append(f"Директория {KNOWLEDGE_BASE_DIR} не существует")

    # Проверка размерностей
    if PCA_TARGET_DIM > GIGACHAT_EMBEDDING_DIM:
        errors.append(
            f"PCA_TARGET_DIM ({PCA_TARGET_DIM}) не может быть больше "
            f"GIGACHAT_EMBEDDING_DIM ({GIGACHAT_EMBEDDING_DIM})"
        )

    # Проверка Pinecone dimension
    if PINECONE_DIMENSION != PCA_TARGET_DIM:
        errors.append(
            f"PINECONE_DIMENSION ({PINECONE_DIMENSION}) должна совпадать с "
            f"PCA_TARGET_DIM ({PCA_TARGET_DIM})"
        )

    if errors:
        print("⚠️ Найдены ошибки конфигурации:")
        for error in errors:
            print(f"  - {error}")
        return False

    return True


def print_config_summary() -> None:
    """
    Вывод сводки конфигурации (без чувствительных данных).
    """
    print("=" * 70)
    print("📋 КОНФИГУРАЦИЯ TELEGRAM RAG BOT")
    print("=" * 70)
    print(f"🤖 GigaChat Model: {GIGACHAT_MODEL}")
    print(f"📊 Pinecone Index: {PINECONE_INDEX_NAME} (dim: {PINECONE_DIMENSION})")
    print(f"🧠 Embeddings: {GIGACHAT_EMBEDDING_DIM} → PCA → {PCA_TARGET_DIM}")
    print(f"💾 Cache TTL: {CACHE_TTL_HOURS} часов")
    print(f"💬 Context: {MAX_CONTEXT_MESSAGES} сообщений")
    print(f"📚 Knowledge Base: {KNOWLEDGE_BASE_DIR}")
    print(f"🔍 RAG Top-K: {TOP_K_RETRIEVAL}")
    print(f"📝 Logging: {LOG_LEVEL}")
    print("=" * 70)


# Валидация при импорте (кроме запуска файла как скрипта)
if __name__ != "__main__":
    if not validate_config():
        raise RuntimeError("Конфигурация содержит ошибки!")

# Тестирование при запуске файла как скрипта
if __name__ == "__main__":
    print_config_summary()

    if validate_config():
        print("\n✅ Конфигурация валидна!")
    else:
        print("\n❌ Конфигурация содержит ошибки!")
