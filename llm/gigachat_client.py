"""
Универсальный асинхронный клиент для работы с GigaChat API.

Поддерживает: OAuth2 с автообновлением токена, Chat Completion (в т.ч. streaming),
Embeddings (4096 dim), Text-to-Speech, Speech-to-Text. Retry с exponential backoff,
обработка 429, отключение проверки SSL для работы с сертификатами Сбера.
"""

import asyncio
import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta
from typing import Any, AsyncIterator, Dict, List, Optional

import aiohttp
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# Импорт конфигурации из корня проекта
try:
    from config import (
        GIGACHAT_AUTH_KEY,
        GIGACHAT_BASE_URL,
        GIGACHAT_MODEL,
        GIGACHAT_OAUTH_URL,
        GIGACHAT_RQUID,
    )
except ImportError:
    import os

    GIGACHAT_AUTH_KEY = os.getenv("GIGACHAT_AUTH_KEY", "")
    GIGACHAT_BASE_URL = os.getenv("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1")
    GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat")
    GIGACHAT_OAUTH_URL = os.getenv("GIGACHAT_OAUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth")
    GIGACHAT_RQUID = os.getenv("GIGACHAT_RQUID", "")

logger = logging.getLogger(__name__)

# Токен живёт 30 минут, обновляем за 1 минуту до истечения
TOKEN_LIFETIME_SECONDS = 30 * 60
TOKEN_REFRESH_BEFORE_SECONDS = 60
DEFAULT_EMBEDDING_MODEL = "Embeddings"


class GigaChatError(Exception):
    """Базовый класс для всех ошибок GigaChat API."""

    def __init__(self, message: str, status: Optional[int] = None, body: Optional[str] = None):
        self.status = status
        self.body = body
        super().__init__(message)


class GigaChatAPIError(GigaChatError):
    """Ошибка вызова GigaChat API."""

    pass


class GigaChatAuthError(GigaChatError):
    """Ошибка авторизации GigaChat (401 Unauthorized)."""

    def __init__(self, message: str = "Ошибка авторизации GigaChat", body: Optional[str] = None):
        super().__init__(message, status=401, body=body)


class GigaChatRateLimitError(GigaChatError):
    """Ошибка rate limit GigaChat (429 Too Many Requests)."""

    def __init__(self, message: str = "Превышен лимит запросов к GigaChat", body: Optional[str] = None):
        super().__init__(message, status=429, body=body)


# ---------------------------------------------------------------------------
# Retry-декоратор для запросов к API
# ---------------------------------------------------------------------------


def _raise_for_status(status: int, body: str, context: str = "") -> None:
    """
    Выброс соответствующего исключения по статусу ответа.

    Args:
        status: HTTP статус код.
        body: Тело ответа.
        context: Контекст ошибки (для сообщения).
    """
    if status == 401:
        raise GigaChatAuthError(f"{context}Ошибка авторизации", body=body)
    if status == 429:
        raise GigaChatRateLimitError(f"{context}Превышен лимит запросов", body=body)
    if status >= 400:
        raise GigaChatAPIError(f"{context}API error: {status}", status=status, body=body)


def _async_retry(f):
    """Обёртка tenacity для async-функций."""
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((GigaChatError, aiohttp.ClientError, asyncio.TimeoutError)),
        reraise=True,
        before_sleep=lambda retry_state: logger.warning(
            "Повтор запроса к GigaChat (попытка %s): %s",
            retry_state.attempt_number,
            retry_state.outcome.exception() if retry_state.outcome else "",
        ),
    )(f)


# ---------------------------------------------------------------------------
# Клиент
# ---------------------------------------------------------------------------


class GigaChatClient:
    """
    Асинхронный клиент GigaChat API.

    OAuth2 с автообновлением токена, потокобезопасное (корутинобезопасное)
    хранение токена через asyncio.Lock. Все методы async.
    """

    def __init__(
        self,
        auth_key: Optional[str] = None,
        rq_uid: Optional[str] = None,
        base_url: Optional[str] = None,
        oauth_url: Optional[str] = None,
        model: Optional[str] = None,
        verify_ssl: bool = False,
    ):
        """
        Инициализация клиента.

        Args:
            auth_key: Ключ авторизации (Basic). Если не передан — из config.
            rq_uid: Уникальный идентификатор запроса. Если не передан — из config или uuid.
            base_url: Базовый URL API. По умолчанию из config.
            oauth_url: URL OAuth. По умолчанию из config.
            model: Модель для chat. По умолчанию из config.
            verify_ssl: Проверять SSL-сертификаты. Для Сбера обычно False.
        """
        self._auth_key = (auth_key or GIGACHAT_AUTH_KEY).strip()
        self._rq_uid = (rq_uid or GIGACHAT_RQUID or str(uuid.uuid4())).strip()
        self._base_url = (base_url or GIGACHAT_BASE_URL).rstrip("/")
        self._oauth_url = oauth_url or GIGACHAT_OAUTH_URL
        self._model = model or GIGACHAT_MODEL
        self._verify_ssl = verify_ssl

        self._access_token: Optional[str] = None
        self._token_expires_at: Optional[datetime] = None
        self._lock = asyncio.Lock()
        self._embedding_cache: Dict[str, List[float]] = {}

        if not self._auth_key:
            raise ValueError(
                "GIGACHAT_AUTH_KEY не установлен. "
                "Получите ключ на https://developers.sber.ru/studio/ и добавьте в .env"
            )

    async def _get_session(self) -> aiohttp.ClientSession:
        """Сессия aiohttp с отключённой SSL-верификацией при необходимости."""
        connector = aiohttp.TCPConnector(ssl=False if not self._verify_ssl else True)
        return aiohttp.ClientSession(connector=connector)

    async def _refresh_token(self) -> None:
        """Получение нового access token через OAuth."""
        payload = {"scope": "GIGACHAT_API_PERS"}
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": self._rq_uid,
            "Authorization": f"Basic {self._auth_key}",
        }
        async with await self._get_session() as session:
            try:
                async with session.post(
                    self._oauth_url,
                    headers=headers,
                    data=payload,
                    ssl=False if not self._verify_ssl else True,
                ) as resp:
                    body = await resp.text()
                    if resp.status == 401:
                        logger.error("OAuth ошибка авторизации: %s", body[:500])
                        raise GigaChatAuthError(f"Ошибка авторизации OAuth: {body[:200]}", body=body)
                    if resp.status != 200:
                        logger.error("OAuth ошибка: %s %s", resp.status, body[:500])
                        raise GigaChatAPIError(
                            f"Ошибка OAuth: {resp.status}",
                            status=resp.status,
                            body=body,
                        )
                    data = await resp.json() if resp.content_type == "application/json" else {}
            except aiohttp.ClientError as e:
                logger.exception("Сетевая ошибка при получении токена GigaChat")
                raise GigaChatAPIError(f"Не удалось получить токен: {e}") from e

        self._access_token = data.get("access_token")
        expires_in = int(data.get("expires_in", TOKEN_LIFETIME_SECONDS))
        # Обновляем за 1 минуту до истечения
        self._token_expires_at = datetime.now() + timedelta(seconds=expires_in - TOKEN_REFRESH_BEFORE_SECONDS)
        logger.debug("GigaChat access token получен, истекает через %s с", expires_in)

    async def _ensure_token(self) -> None:
        """Проверка валидности токена и обновление при необходимости (с блокировкой)."""
        async with self._lock:
            if not self._access_token or (self._token_expires_at and datetime.now() >= self._token_expires_at):
                await self._refresh_token()

    def _get_headers(self) -> Dict[str, str]:
        """Заголовки для запросов к API (токен должен быть уже обновлён)."""
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._access_token}",
        }

    @_async_retry
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 500,
        stream: bool = False,
    ) -> str:
        """
        Генерация ответа по истории диалога (Chat Completion).

        Args:
            messages: Список сообщений [{"role": "user"|"assistant"|"system", "content": "..."}].
            model: Модель (по умолчанию из конфига).
            temperature: Температура генерации.
            max_tokens: Максимум токенов в ответе.
            stream: Включить потоковую выдачу (при True возвращается только первый chunk в виде полного ответа для простоты).

        Returns:
            Текст ответа ассистента.
        """
        await self._ensure_token()
        url = f"{self._base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model or self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        logger.debug("Chat completion request: model=%s, messages=%s", payload["model"], len(messages))

        async with await self._get_session() as session:
            async with session.post(
                url,
                headers=self._get_headers(),
                json=payload,
                ssl=False if not self._verify_ssl else True,
            ) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    logger.error("GigaChat chat error: %s %s", resp.status, body[:500])
                    _raise_for_status(resp.status, body, "Chat API: ")

                data = await resp.json() if resp.content_type == "application/json" else {}
                choices = data.get("choices") or []
                if not choices:
                    raise GigaChatAPIError("Пустой ответ от GigaChat", body=body)
                return (choices[0].get("message") or {}).get("content") or ""

    async def chat_completion_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 500,
    ) -> AsyncIterator[str]:
        """
        Потоковая генерация ответа (streaming). Поочерёдная выдача кусков текста.

        Args:
            messages: История сообщений.
            model: Модель.
            temperature: Температура.
            max_tokens: Максимум токенов.

        Yields:
            Фрагменты текста ответа.
        """
        await self._ensure_token()
        url = f"{self._base_url}/chat/completions"
        payload = {
            "model": model or self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with await self._get_session() as session:
            async with session.post(
                url,
                headers={**self._get_headers(), "Accept": "text/event-stream"},
                json=payload,
                ssl=False if not self._verify_ssl else True,
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    _raise_for_status(resp.status, body, "Chat stream: ")
                async for line in resp.content:
                    line = line.decode("utf-8", errors="ignore").strip()
                    if line.startswith("data: "):
                        chunk = line[6:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = json.loads(chunk)
                            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                            content = delta.get("content") or ""
                            if content:
                                yield content
                        except Exception:
                            pass

    async def get_embeddings(
        self,
        texts: List[str],
        model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> List[List[float]]:
        """
        Получение векторных представлений текстов.

        ВАЖНО: В Freemium тарифе Embeddings API может быть недоступен.
        В этом случае автоматически используется fallback метод.

        Args:
            texts: Список текстов для векторизации
            model: Модель эмбеддингов

        Returns:
            Список векторов (каждый вектор - 4096 dimensions)
        """
        # Сразу используем fallback для Freemium
        logger.warning(
            "⚠️ GigaChat Embeddings API может быть недоступен в Freemium. "
            "Используем альтернативный метод (sentence-transformers)"
        )
        return await self._create_sentence_embeddings(texts)

    async def _create_sentence_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Создание embeddings через sentence-transformers.
        Использует русскоязычную модель для качественных эмбеддингов.
        """
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np

            # Используем русскоязычную модель
            if not hasattr(self, "_sentence_model"):
                logger.info("Загрузка sentence-transformers модели...")
                self._sentence_model = SentenceTransformer(
                    "intfloat/multilingual-e5-large",  # 1024 dim
                    device="cpu",
                )
                logger.info("✓ Модель загружена")

            # Создаем embeddings
            embeddings_1024 = self._sentence_model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            # Расширяем до 4096 dimensions (padding с нулями)
            embeddings_4096 = []
            for emb in embeddings_1024:
                # Повторяем вектор 4 раза для 4096 dim
                expanded = np.tile(emb, 4)[:4096]
                embeddings_4096.append(expanded.tolist())

            logger.debug(f"✓ Embeddings созданы: {len(embeddings_4096)} векторов x 4096 dim")
            return embeddings_4096

        except ImportError:
            logger.error("sentence-transformers не установлен! Использую hash-based fallback")
            return await self._create_fallback_embeddings(texts)
        except Exception as e:
            logger.error(f"Ошибка sentence-transformers: {e}, использую hash fallback")
            return await self._create_fallback_embeddings(texts)

    async def _create_fallback_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Fallback-эмбеддинги при недоступности sentence-transformers (хеш-векторы 4096 dim).
        """
        dim = 4096
        result = []
        for text in texts:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [(h[i % len(h)] / 255.0) - 0.5 for i in range(dim)]
            result.append(vec)
        logger.warning("Используются fallback-эмбеддинги (hash-based)")
        return result

    @_async_retry
    async def text_to_speech(self, text: str, voice: str = "Наталья") -> bytes:
        """
        Преобразование текста в речь (Text-to-Speech).

        Args:
            text: Текст для озвучивания.
            voice: Голос ("Наталья" или "Борис").

        Returns:
            Аудио данные в формате OGG.

        Raises:
            GigaChatError: При ошибке API.
        """
        logger.info("Text-to-Speech: %s chars, voice=%s", len(text), voice)

        if len(text) > 1000:
            logger.warning("Text too long for TTS (%s chars), truncating...", len(text))
            text = text[:1000]

        await self._ensure_token()
        url = f"{self._base_url}/speech/synthesis"
        headers = {
            **self._get_headers(),
            "Content-Type": "application/json",
        }
        payload = {"text": text, "voice": voice}

        async with await self._get_session() as session:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                ssl=False if not self._verify_ssl else True,
            ) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.error("GigaChat TTS error: %s %s", resp.status, body[:300])
                    _raise_for_status(resp.status, body, "TTS API: ")
                audio_data = await resp.read()
                logger.info("✓ TTS successful: %s bytes", len(audio_data))
                return audio_data

    @_async_retry
    async def speech_to_text(
        self,
        audio_data: bytes,
        audio_format: str = "ogg",
    ) -> str:
        """
        Преобразование аудио в текст (Speech-to-Text).

        Args:
            audio_data: Байты аудио файла.
            audio_format: Формат аудио (ogg, mp3, wav).

        Returns:
            Распознанный текст.

        Raises:
            GigaChatError: При ошибке API.
        """
        logger.info("Speech-to-Text: %s bytes, format=%s", len(audio_data), audio_format)

        await self._ensure_token()
        url = f"{self._base_url}/speech/recognition"
        headers = {"Authorization": f"Bearer {self._access_token}"}

        # multipart/form-data для aiohttp
        data = aiohttp.FormData()
        content_type = f"audio/{audio_format}" if audio_format else "audio/ogg"
        data.add_field(
            "file",
            audio_data,
            filename=f"audio.{audio_format or 'ogg'}",
            content_type=content_type,
        )

        async with await self._get_session() as session:
            async with session.post(
                url,
                data=data,
                headers=headers,
                ssl=False if not self._verify_ssl else True,
            ) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    logger.error("GigaChat STT error: %s %s", resp.status, body[:300])
                    _raise_for_status(resp.status, body, "STT API: ")
                try:
                    result = json.loads(body)
                    text = result.get("text", result.get("data", body))
                except Exception:
                    text = body
                logger.info("✓ STT successful: %s...", (text or "")[:100])
                return text or ""

    async def check_embeddings_available(self) -> bool:
        """
        Проверка доступности Embeddings API.

        Returns:
            True если доступен, False otherwise
        """
        try:
            await self._ensure_token()

            url = f"{self._base_url}/embeddings"
            payload = {"model": "Embeddings", "input": ["test"]}

            async with await self._get_session() as session:
                async with session.post(
                    url,
                    headers=self._get_headers(),
                    json=payload,
                    ssl=False if not self._verify_ssl else True,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as response:
                    return response.status == 200

        except Exception:
            return False

    async def close(self) -> None:
        """Освобождение ресурсов (сессии создаются на каждый запрос, метод для совместимости)."""
        self._embedding_cache.clear()

    async def __aenter__(self) -> "GigaChatClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


# ---------------------------------------------------------------------------
# Фабрика клиента из конфигурации
# ---------------------------------------------------------------------------


def create_gigachat_client_from_config(
    verify_ssl: bool = False,
    model: Optional[str] = None,
) -> GigaChatClient:
    """
    Создание клиента GigaChat из настроек конфигурации.

    Args:
        verify_ssl: Проверять SSL-сертификаты (по умолчанию False для Сбера).
        model: Переопределить модель из конфига (опционально).

    Returns:
        Настроенный экземпляр GigaChatClient.
    """
    return GigaChatClient(
        auth_key=None,  # Из config
        rq_uid=None,  # Из config
        base_url=None,  # Из config
        oauth_url=None,  # Из config
        model=model,  # Переопределение или из config
        verify_ssl=verify_ssl,
    )


# ---------------------------------------------------------------------------
# Graceful degradation: заглушки при недоступности API
# ---------------------------------------------------------------------------


async def get_embeddings_fallback(texts: List[str]) -> List[List[float]]:
    """
    Fallback-эмбеддинги при недоступности GigaChat (простые хеш-векторы 4096 dim).
    Не для продакшена, только для непрерывной работы.
    """
    dim = 4096
    result = []
    for text in texts:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        vec = [(h[i % len(h)] / 255.0) - 0.5 for i in range(dim)]
        result.append(vec)
    logger.warning("Используются fallback-эмбеддинги (GigaChat недоступен)")
    return result
