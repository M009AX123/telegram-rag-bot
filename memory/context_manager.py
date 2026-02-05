"""
Context Manager для управления историей диалога.

Поддерживает sliding window контекст для каждого пользователя.
"""

import asyncio
import logging
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ContextManager:
    """
    Менеджер контекста диалога для Telegram бота.

    Хранит историю сообщений в памяти с sliding window.

    Атрибуты:
        max_messages: Максимум сообщений в контексте
        timeout_minutes: Таймаут неактивности (для очистки)
    """

    def __init__(self, max_messages: int = 10, timeout_minutes: int = 60):
        """
        Инициализация менеджера контекста.

        Args:
            max_messages: Максимум сообщений в контексте (чётное число для пар)
            timeout_minutes: Таймаут неактивности в минутах
        """
        self.max_messages = max_messages
        self.timeout_minutes = timeout_minutes
        self.timeout_delta = timedelta(minutes=timeout_minutes)

        # Хранилище контекста: {user_id: deque([messages])}
        self.contexts: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=max_messages)
        )

        # Последняя активность: {user_id: datetime}
        self.last_activity: Dict[int, datetime] = {}

        # Блокировки для thread-safety: {user_id: Lock}
        self.locks: Dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

        logger.info(
            f"ContextManager инициализирован: "
            f"max_messages={max_messages}, timeout={timeout_minutes}m"
        )

    async def add_message(self, user_id: int, role: str, content: str) -> int:
        """
        Добавление сообщения в контекст пользователя.

        Args:
            user_id: ID пользователя Telegram
            role: Роль ("user" или "assistant")
            content: Содержимое сообщения

        Returns:
            Количество сообщений в контексте после добавления
        """
        if role not in ["user", "assistant", "system"]:
            raise ValueError(f"Недопустимая роль: {role}")

        async with self.locks[user_id]:
            message = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
            }

            self.contexts[user_id].append(message)
            self.last_activity[user_id] = datetime.now()

            context_size = len(self.contexts[user_id])

            logger.debug(
                f"Добавлено сообщение для user {user_id}: "
                f"role={role}, size={context_size}"
            )

            return context_size

    async def get_context(
        self, user_id: int, max_messages: Optional[int] = None
    ) -> List[Dict[str, str]]:
        """
        Получение контекста пользователя.

        Args:
            user_id: ID пользователя
            max_messages: Максимум сообщений (если None - используется self.max_messages)

        Returns:
            Список сообщений в формате [{"role": "...", "content": "..."}]
        """
        async with self.locks[user_id]:
            context = list(self.contexts[user_id])

            # Обновляем время активности
            self.last_activity[user_id] = datetime.now()

            # Ограничиваем количество если указано
            if max_messages is not None and len(context) > max_messages:
                context = context[-max_messages:]

            logger.debug(
                f"Получен контекст для user {user_id}: {len(context)} сообщений"
            )

            return context

    async def get_context_for_llm(
        self,
        user_id: int,
        system_prompt: Optional[str] = None,
        max_messages: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Получение контекста в формате для GigaChat API.

        Args:
            user_id: ID пользователя
            system_prompt: Системный промпт (опционально)
            max_messages: Максимум сообщений

        Returns:
            Список сообщений для LLM API
        """
        context = await self.get_context(user_id, max_messages)

        # Добавляем системный промпт в начало если указан
        if system_prompt:
            context = [{"role": "system", "content": system_prompt}] + context

        # Убираем timestamp (не нужен для API)
        formatted_context = [
            {"role": msg["role"], "content": msg["content"]} for msg in context
        ]

        return formatted_context

    async def clear_context(self, user_id: int) -> bool:
        """
        Очистка контекста пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            True если контекст был очищен
        """
        async with self.locks[user_id]:
            if user_id in self.contexts:
                old_size = len(self.contexts[user_id])
                self.contexts[user_id].clear()

                logger.info(
                    f"Контекст очищен для user {user_id} ({old_size} сообщений)"
                )
                return True

            return False

    async def get_context_size(self, user_id: int) -> int:
        """
        Получение размера контекста пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            Количество сообщений в контексте
        """
        async with self.locks[user_id]:
            return len(self.contexts[user_id])

    async def has_context(self, user_id: int) -> bool:
        """
        Проверка наличия контекста у пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            True если есть хотя бы одно сообщение
        """
        return user_id in self.contexts and len(self.contexts[user_id]) > 0

    async def cleanup_inactive_users(self) -> int:
        """
        Очистка контекста неактивных пользователей.

        Удаляет контекст пользователей, неактивных более timeout_minutes.

        Returns:
            Количество удаленных контекстов
        """
        now = datetime.now()
        inactive_users = []

        for user_id, last_time in self.last_activity.items():
            if now - last_time > self.timeout_delta:
                inactive_users.append(user_id)

        # Удаляем неактивных пользователей
        for user_id in inactive_users:
            async with self.locks[user_id]:
                if user_id in self.contexts:
                    del self.contexts[user_id]
                if user_id in self.last_activity:
                    del self.last_activity[user_id]
                if user_id in self.locks:
                    del self.locks[user_id]

        if inactive_users:
            logger.info(
                f"Очищено {len(inactive_users)} неактивных контекстов "
                f"(timeout: {self.timeout_minutes}m)"
            )

        return len(inactive_users)

    async def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики контекст-менеджера.

        Returns:
            Словарь со статистикой:
            - active_users: количество активных пользователей
            - total_messages: суммарное количество сообщений
            - avg_context_size: средний размер контекста
            - max_context_size: максимальный размер контекста
        """
        active_users = len(self.contexts)

        if active_users == 0:
            return {
                "active_users": 0,
                "total_messages": 0,
                "avg_context_size": 0,
                "max_context_size": 0,
            }

        total_messages = sum(len(ctx) for ctx in self.contexts.values())
        context_sizes = [len(ctx) for ctx in self.contexts.values()]

        return {
            "active_users": active_users,
            "total_messages": total_messages,
            "avg_context_size": round(total_messages / active_users, 2),
            "max_context_size": max(context_sizes) if context_sizes else 0,
            "configured_max": self.max_messages,
            "timeout_minutes": self.timeout_minutes,
        }

    async def get_last_user_message(self, user_id: int) -> Optional[str]:
        """
        Получение последнего сообщения пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            Текст последнего сообщения или None
        """
        context = await self.get_context(user_id)

        # Ищем последнее сообщение с role="user"
        for msg in reversed(context):
            if msg["role"] == "user":
                return msg["content"]

        return None

    async def get_conversation_summary(self, user_id: int) -> Dict[str, Any]:
        """
        Получение краткой информации о диалоге пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            Словарь с информацией о диалоге
        """
        context = await self.get_context(user_id)

        if not context:
            return {
                "user_id": user_id,
                "message_count": 0,
                "user_messages": 0,
                "assistant_messages": 0,
                "started_at": None,
                "last_activity": None,
            }

        user_msgs = sum(1 for msg in context if msg["role"] == "user")
        assistant_msgs = sum(1 for msg in context if msg["role"] == "assistant")

        return {
            "user_id": user_id,
            "message_count": len(context),
            "user_messages": user_msgs,
            "assistant_messages": assistant_msgs,
            "started_at": context[0]["timestamp"] if context else None,
            "last_activity": self.last_activity.get(user_id, datetime.now()).isoformat(),
        }


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


def create_context_manager_from_config() -> ContextManager:
    """
    Создание ContextManager из конфигурации.

    Returns:
        Инициализированный ContextManager
    """
    from config import MAX_CONTEXT_MESSAGES, CONTEXT_TIMEOUT_MINUTES

    manager = ContextManager(
        max_messages=MAX_CONTEXT_MESSAGES, timeout_minutes=CONTEXT_TIMEOUT_MINUTES
    )

    return manager


async def schedule_context_cleanup(
    context_manager: ContextManager, interval_minutes: int = 30
):
    """
    Периодическая очистка неактивных контекстов.

    Запускается в фоновом режиме.

    Args:
        context_manager: Экземпляр ContextManager
        interval_minutes: Интервал проверки в минутах
    """
    logger.info(
        f"Запущена периодическая очистка контекстов (каждые {interval_minutes}m)"
    )

    while True:
        try:
            await asyncio.sleep(interval_minutes * 60)

            cleaned = await context_manager.cleanup_inactive_users()

            if cleaned > 0:
                logger.info(
                    f"Автоочистка контекстов: удалено {cleaned} пользователей"
                )

        except asyncio.CancelledError:
            logger.info("Периодическая очистка контекстов остановлена")
            break
        except Exception as e:
            logger.error(f"Ошибка периодической очистки контекстов: {e}")
