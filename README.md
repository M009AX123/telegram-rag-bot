# 🤖 Telegram RAG Bot - Prompt Engineering Assistant

Интеллектуальный Telegram бот на базе **RAG (Retrieval-Augmented Generation)** для ответов на вопросы о промпт-инженеринге.

## ✨ Основные возможности

- 🧠 **RAG система** с векторным поиском (Pinecone)
- 🤖 **GigaChat** как основная LLM
- 📚 **База знаний** из RTF документов
- 💾 **Кэширование** ответов (SQLite, TTL 24ч)
- 💬 **Контекст диалога** (последние 10 сообщений)
- 📊 **RAGAS метрики** для оценки качества
- 🔒 **Rate limiting** для защиты от спама
- 📝 **Подробное логирование** всех операций

## 🏗️ Архитектура

```
┌─────────────────┐
│  Telegram User  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Telegram Bot   │ ◄─── aiogram
│   (handlers)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Rate Limiter   │ ◄─── Middleware
│    & Logger     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RAG Pipeline   │
│  ┌───────────┐  │
│  │   Cache   │  │ ◄─── SQLite (TTL)
│  └───────────┘  │
│  ┌───────────┐  │
│  │  Context  │  │ ◄─── In-memory (sliding window)
│  └───────────┘  │
│  ┌───────────┐  │
│  │ Embedding │  │ ◄─── GigaChat / sentence-transformers
│  └───────────┘  │
│  ┌───────────┐  │
│  │ Pinecone  │  │ ◄─── Vector Search
│  └───────────┘  │
│  ┌───────────┐  │
│  │ GigaChat  │  │ ◄─── LLM Completion
│  └───────────┘  │
│  ┌───────────┐  │
│  │  RAGAS    │  │ ◄─── Quality Evaluation
│  └───────────┘  │
└─────────────────┘
```

## 📁 Структура проекта

```
telegram_rag_bot/
├── .env                    # Переменные окружения (не в git)
├── .env.example            # Шаблон конфигурации
├── .gitignore              # Git исключения
├── config.py               # Централизованная конфигурация
├── main.py                 # Точка входа бота
├── requirements.txt        # Python зависимости
├── README.md               # Документация
│
├── bot/                    # Telegram Bot
│   ├── handlers/           # Обработчики сообщений
│   │   ├── start.py        # Команды /start, /help, /clear, /stats
│   │   ├── text.py         # Обработка текстовых сообщений
│   │   └── voice.py        # Обработка голосовых сообщений (TODO)
│   └── middleware/         # Middleware
│       ├── logging.py      # Логирование запросов
│       └── rate_limit.py   # Rate limiting
│
├── llm/                    # LLM интеграция
│   ├── gigachat_client.py  # GigaChat API клиент
│   ├── embeddings.py       # Управление эмбеддингами + PCA
│   └── prompts.py          # Системные промпты
│
├── rag/                    # RAG Pipeline
│   ├── document_loader.py  # Загрузка и чанкинг RTF документов
│   ├── vector_store.py     # Pinecone интеграция
│   └── pipeline.py         # Основной RAG pipeline
│
├── cache/                  # Кэширование
│   └── cache_manager.py    # SQLite кэш с TTL
│
├── memory/                 # Память диалога
│   └── context_manager.py  # Управление контекстом (sliding window)
│
├── evaluation/             # Оценка качества
│   └── ragas_evaluator.py  # RAGAS метрики
│
├── data/                   # Данные
│   ├── knowledge_base/     # RTF документы для индексации
│   ├── cache.db            # SQLite кэш (не в git)
│   ├── pca_model.pkl       # Обученная PCA модель
│   └── ragas_metrics.jsonl # Логи RAGAS метрик
│
└── tests/                  # Тесты
    ├── test_gigachat.py
    ├── test_embeddings.py
    ├── test_pinecone.py
    ├── test_document_loader.py
    ├── test_cache.py
    ├── test_context_manager.py
    ├── test_rag_pipeline.py
    └── test_ragas.py
```

## 🚀 Установка

### Требования

- Python 3.10+
- Telegram Bot Token (от [@BotFather](https://t.me/BotFather))
- GigaChat API ключи
- Pinecone API ключ

### Шаги установки

1. **Клонируйте репозиторий** (или создайте проект):
   ```bash
   cd telegram_rag_bot
   ```

2. **Создайте виртуальное окружение**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # или
   venv\Scripts\activate  # Windows
   ```

3. **Установите зависимости**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Настройте переменные окружения**:
   ```bash
   cp .env.example .env
   # Отредактируйте .env и заполните реальными значениями
   ```

5. **Добавьте документы в базу знаний**:
   ```bash
   # Положите RTF файлы в data/knowledge_base/
   ```

## ⚙️ Конфигурация

### Переменные окружения (.env)

```bash
# Telegram Bot
TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here

# GigaChat API
GIGACHAT_CREDENTIALS=your_gigachat_credentials_here
GIGACHAT_SCOPE=GIGACHAT_API_PERS
GIGACHAT_MODEL=GigaChat
GIGACHAT_VERIFY_SSL_CERTS=True

# Pinecone
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1-aws
PINECONE_INDEX_NAME=prompt-assistant
PINECONE_DIMENSION=2048

# RAG Configuration
CHUNK_SIZE=500
CHUNK_OVERLAP=100
MIN_CHUNK_SIZE=50
TOP_K_DOCUMENTS=3

# Cache
CACHE_TTL_HOURS=24

# Context
MAX_CONTEXT_MESSAGES=10
CONTEXT_TIMEOUT_MINUTES=60

# RAGAS Evaluation
RAGAS_ENABLED=True

# Logging
LOG_LEVEL=INFO  # DEBUG, INFO, WARNING, ERROR, CRITICAL
```

### Получение токенов

1. **Telegram Bot Token**:
   - Напишите [@BotFather](https://t.me/BotFather)
   - Отправьте `/newbot` и следуйте инструкциям
   - Скопируйте полученный токен

2. **GigaChat API**:
   - Зарегистрируйтесь на [GigaChat](https://developers.sber.ru/gigachat)
   - Получите credentials в личном кабинете

3. **Pinecone API**:
   - Зарегистрируйтесь на [Pinecone](https://www.pinecone.io/)
   - Создайте индекс (dimension=2048)
   - Скопируйте API ключ

## 🎮 Использование

### Запуск бота

```bash
python main.py
```

Бот автоматически:
1. Инициализирует RAG Pipeline
2. Загрузит документы из `data/knowledge_base/` (если нужно)
3. Создаст/обновит индекс в Pinecone
4. Начнет принимать сообщения от пользователей

### Команды бота

- `/start` - Приветствие и инструкции
- `/help` - Справка по использованию
- `/clear` - Очистить контекст диалога
- `/stats` - Статистика использования (кэш, контекст, RAGAS)

### Примеры использования

**Пользователь:**
```
Что такое few-shot prompting?
```

**Бот:**
```
📚 Few-Shot Prompting — это техника промпт-инженеринга...

[Источники: Few-Shot Prompting.rtf, Основы промптинга.rtf]
```

## 🔧 Компоненты системы

### 1. RAG Pipeline (`rag/pipeline.py`)

Основной компонент, объединяющий все части системы:

- **Инициализация**: Загружает все менеджеры и клиенты
- **Ingest Documents**: Обрабатывает RTF файлы, создает эмбеддинги, индексирует в Pinecone
- **Query**: Обрабатывает запрос пользователя через полный RAG цикл

### 2. GigaChat Client (`llm/gigachat_client.py`)

Асинхронный клиент для работы с GigaChat API:

- OAuth2 аутентификация с автоматическим обновлением токена
- Chat completion (streaming и non-streaming)
- Embeddings (с fallback на sentence-transformers)
- TTS/STT (в разработке)
- Retry логика с exponential backoff

### 3. Embedding Manager (`llm/embeddings.py`)

Управление эмбеддингами:

- Создание эмбеддингов через GigaChat или sentence-transformers
- PCA редукция размерности (4096 → 2048)
- Кэширование обученной PCA модели

### 4. Vector Store (`rag/vector_store.py`)

Интеграция с Pinecone:

- Асинхронные операции (upsert, search, delete)
- Батчинг для больших объемов данных
- Фильтрация по метаданным

### 5. Document Loader (`rag/document_loader.py`)

Загрузка и обработка документов:

- Парсинг RTF файлов (striprtf)
- Интеллектуальный чанкинг (параграфы → предложения → символы)
- Извлечение метаданных

### 6. Cache Manager (`cache/cache_manager.py`)

Кэширование ответов:

- SQLite база данных
- TTL (Time To Live) для автоматической очистки
- Хеширование запросов для быстрого поиска

### 7. Context Manager (`memory/context_manager.py`)

Управление контекстом диалога:

- In-memory хранение (sliding window)
- Автоматическая очистка неактивных пользователей
- Форматирование контекста для LLM

### 8. RAGAS Evaluator (`evaluation/ragas_evaluator.py`)

Оценка качества RAG:

- Метрики: faithfulness, answer_relevancy, context_precision, context_recall
- Асинхронная оценка (не блокирует ответ пользователю)
- Упрощенная fallback оценка (если RAGAS недоступен)

## 📊 Мониторинг и логирование

### Логи

- **Консоль**: INFO уровень, форматированный вывод
- **Файл**: DEBUG уровень, ротация по дням (`logs/bot.log`)

### Метрики RAGAS

Метрики сохраняются в `data/ragas_metrics.jsonl`:
- `faithfulness` - соответствие ответа контексту
- `answer_relevancy` - релевантность ответа запросу
- `context_precision` - точность контекста
- `context_recall` - полнота контекста

Просмотр статистики:
```bash
# Через команду /stats в боте
# Или напрямую через Python:
python -c "from evaluation.ragas_evaluator import RAGASEvaluator; import asyncio; ev = RAGASEvaluator(); print(asyncio.run(ev.get_aggregated_stats()))"
```

## 🧪 Тестирование

Запуск тестов отдельных компонентов:

```bash
# Тест GigaChat клиента
python test_gigachat_simple.py

# Тест эмбеддингов и PCA
python test_embeddings.py

# Тест Pinecone
python test_pinecone.py

# Тест загрузки документов
python test_document_loader.py

# Тест кэша
python test_cache.py

# Тест контекста
python test_context_manager.py

# Тест RAG Pipeline
python test_rag_pipeline.py

# Тест RAGAS
python test_ragas.py
```

## 🛠️ Разработка

### Добавление новых команд

1. Создайте обработчик в `bot/handlers/`:
   ```python
   from aiogram import Router
   from aiogram.filters import Command
   
   router = Router()
   
   @router.message(Command("mycommand"))
   async def cmd_mycommand(message: Message):
       await message.answer("Response")
   ```

2. Зарегистрируйте в `bot/handlers/__init__.py`:
   ```python
   from . import myhandler
   dp.include_router(myhandler.router)
   ```

### Добавление новых типов документов

Расширьте `rag/document_loader.py`:
```python
def load_pdf_file(self, file_path: Path) -> str:
    # Реализация парсинга PDF
    pass
```

### Настройка промптов

Отредактируйте `llm/prompts.py` для изменения системного промпта.

## 🐛 Troubleshooting

### Бот не отвечает

1. Проверьте логи: `logs/bot.log`
2. Убедитесь, что токены в `.env` корректны
3. Проверьте подключение к интернету

### Ошибки GigaChat API

- **401 Unauthorized**: Проверьте `GIGACHAT_CREDENTIALS`
- **429 Rate Limit**: Увеличьте `user_cooldown` в `RateLimitMiddleware`
- **SSL Errors**: Установите `GIGACHAT_VERIFY_SSL_CERTS=False` (только для разработки)

### Проблемы с Pinecone

- Убедитесь, что индекс существует и dimension=2048
- Проверьте `PINECONE_API_KEY` и `PINECONE_ENVIRONMENT`

### Документы не индексируются

1. Проверьте формат файлов (поддерживаются RTF)
2. Убедитесь, что файлы находятся в `data/knowledge_base/`
3. Проверьте логи на ошибки парсинга

## 📝 Лицензия

MIT License

## 👥 Авторы

Разработано для работы с промпт-инженерингом и RAG системами.

## 🙏 Благодарности

- [Aiogram](https://docs.aiogram.dev/) - Telegram Bot Framework
- [GigaChat](https://developers.sber.ru/gigachat) - LLM API
- [Pinecone](https://www.pinecone.io/) - Vector Database
- [RAGAS](https://docs.ragas.io/) - RAG Evaluation Framework
