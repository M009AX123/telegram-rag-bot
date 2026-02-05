"""
Обработчики сообщений для Telegram бота.
"""

from . import start
from . import text
from . import voice

__all__ = ["start", "text", "voice"]


def setup_handlers(dp):
    """
    Регистрация всех handlers в dispatcher.

    Args:
        dp: Aiogram Dispatcher
    """
    # Порядок важен! Команды должны быть первыми
    dp.include_router(start.router)
    dp.include_router(text.router)
    dp.include_router(voice.router)
