"""
Middleware для rate limiting (защита от спама).
"""

import asyncio
import logging
import time
from collections import defaultdict
from typing import Any, Awaitable, Callable, Dict

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseMiddleware):
    """
    Middleware для ограничения частоты запросов.

    Ограничения:
    - Не более 1 запроса в 3 секунды от одного пользователя
    - Глобальный семафор (1 одновременный запрос для GigaChat Freemium)
    """

    def __init__(self, user_cooldown: float = 3.0, max_concurrent: int = 1):
        """
        Инициализация rate limiter.

        Args:
            user_cooldown: Cooldown между запросами пользователя (секунды)
            max_concurrent: Максимум одновременных запросов
        """
        self.user_cooldown = user_cooldown
        self.semaphore = asyncio.Semaphore(max_concurrent)

        # Хранилище последних запросов: {user_id: timestamp}
        self.user_last_request: Dict[int, float] = defaultdict(float)

        logger.info(
            f"RateLimitMiddleware initialized: "
            f"cooldown={user_cooldown}s, max_concurrent={max_concurrent}"
        )

    async def __call__(
        self,
        handler: Callable[[TelegramObject, Dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: Dict[str, Any],
    ) -> Any:
        """
        Проверка rate limit перед обработкой.
        """
        user_id = event.from_user.id if event.from_user else 0

        # Проверка user cooldown
        now = time.time()
        last_request = self.user_last_request[user_id]
        time_since_last = now - last_request

        if time_since_last < self.user_cooldown:
            # Пользователь превысил лимит
            remaining = self.user_cooldown - time_since_last

            logger.warning(
                f"⏱ Rate limit: user_id={user_id}, " f"remaining={remaining:.1f}s"
            )

            await event.answer(
                f"⏱ <b>Подождите немного!</b>\n\n"
                f"Вы можете отправить следующее сообщение через "
                f"<b>{int(remaining) + 1}</b> секунд.\n\n"
                f"Это необходимо для стабильной работы системы.",
                parse_mode="HTML",
            )

            return None

        # Обновляем timestamp
        self.user_last_request[user_id] = now

        # Глобальный семафор (для GigaChat Freemium)
        async with self.semaphore:
            result = await handler(event, data)
            return result
