"""
Middleware для логирования всех событий бота.
"""

import logging
import time
from typing import Any, Awaitable, Callable, Dict

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

logger = logging.getLogger(__name__)


class LoggingMiddleware(BaseMiddleware):
    """
    Middleware для логирования входящих сообщений и исходящих ответов.
    """

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: Dict[str, Any],
    ) -> Any:
        """
        Обработка события с логированием.
        """
        # Информация о пользователе
        user_id = event.from_user.id if event.from_user else "unknown"
        username = event.from_user.username if event.from_user else "unknown"

        # Тип события
        event_type = event.content_type

        # Логируем входящее сообщение
        logger.info(
            f"📩 Incoming: user_id={user_id}, username={username}, " f"type={event_type}"
        )

        # Измеряем время обработки
        start_time = time.time()

        try:
            # Вызываем handler
            result = await handler(event, data)

            # Логируем успешную обработку
            latency = int((time.time() - start_time) * 1000)
            logger.info(f"✅ Processed: user_id={user_id}, latency={latency}ms")

            return result

        except Exception as e:
            # Логируем ошибку
            latency = int((time.time() - start_time) * 1000)
            logger.error(
                f"❌ Error: user_id={user_id}, latency={latency}ms, " f"error={str(e)}"
            )
            raise
