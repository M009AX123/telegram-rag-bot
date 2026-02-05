"""
Middleware для передачи зависимостей (RAG pipeline, context manager) в обработчики.

В aiogram 3.24+ объект Bot не поддерживает item assignment,
поэтому зависимости передаём через data в middleware.
"""

import logging
from typing import Any, Awaitable, Callable, Dict

from aiogram import BaseMiddleware
from aiogram.types import Message

logger = logging.getLogger(__name__)


class DepsMiddleware(BaseMiddleware):
    """
    Добавляет rag_pipeline, context_manager, cache_manager в data
    для доступа в обработчиках.
    """

    def __init__(
        self,
        rag_pipeline: Any = None,
        context_manager: Any = None,
        cache_manager: Any = None,
    ):
        self.rag_pipeline = rag_pipeline
        self.context_manager = context_manager
        self.cache_manager = cache_manager

    async def __call__(
        self,
        handler: Callable[[Message, Dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: Dict[str, Any],
    ) -> Any:
        data["rag_pipeline"] = self.rag_pipeline
        data["context_manager"] = self.context_manager
        data["cache_manager"] = self.cache_manager
        return await handler(event, data)
