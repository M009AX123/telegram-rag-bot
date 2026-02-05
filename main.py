"""
Главный entry point для Telegram RAG бота.

Запуск:
    python main.py
"""

import asyncio
import logging
import sys
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from config import (
    TELEGRAM_BOT_TOKEN,
    LOG_LEVEL,
    LOGS_DIR
)
from rag.pipeline import create_rag_pipeline
from bot.handlers import setup_handlers
from bot.middleware import LoggingMiddleware, RateLimitMiddleware
from bot.middleware.deps import DepsMiddleware


# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================

def setup_logging():
    """
    Настройка системы логирования.
    
    - Console: INFO уровень с цветами
    - File: DEBUG уровень со всеми деталями
    """
    # Создаем директорию для логов
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Формат логов
    console_format = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    file_format = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_format)
    
    # File handler (ротация по дням)
    from logging.handlers import TimedRotatingFileHandler
    file_handler = TimedRotatingFileHandler(
        filename=LOGS_DIR / 'bot.log',
        when='midnight',
        interval=1,
        backupCount=7,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_format)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(LOG_LEVEL)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    # Отключаем лишние логи от сторонних библиотек
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('aiogram').setLevel(logging.INFO)
    
    logging.info("✓ Logging configured")


# ============================================================================
# ИНИЦИАЛИЗАЦИЯ БОТА
# ============================================================================

async def main():
    """
    Главная функция запуска бота.
    
    Workflow:
    1. Настройка логирования
    2. Инициализация RAG Pipeline
    3. Загрузка документов (если нужно)
    4. Создание бота и dispatcher
    5. Регистрация middleware и handlers
    6. Запуск polling
    """
    print("\n" + "=" * 70)
    print("🤖 TELEGRAM RAG BOT - STARTING")
    print("=" * 70 + "\n")
    
    # 1. Настройка логирования
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 70)
    logger.info("INITIALIZING RAG BOT")
    logger.info("=" * 70)
    
    # 2. Инициализация RAG Pipeline
    logger.info("\n[STEP 1/5] Initializing RAG Pipeline...")
    try:
        rag_pipeline = await create_rag_pipeline()
        logger.info("✓ RAG Pipeline initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG Pipeline: {e}", exc_info=True)
        sys.exit(1)
    
    # 3. Загрузка документов в систему (если нужно)
    logger.info("\n[STEP 2/5] Loading documents into system...")
    try:
        await rag_pipeline.ingest_documents(force_reload=False)
        logger.info("✓ Documents loaded")
    except Exception as e:
        logger.error(f"❌ Failed to load documents: {e}", exc_info=True)
        sys.exit(1)
    
    # 4. Создание бота и dispatcher
    logger.info("\n[STEP 3/5] Creating Bot and Dispatcher...")
    try:
        # Bot с настройками по умолчанию
        bot = Bot(
            token=TELEGRAM_BOT_TOKEN,
            default=DefaultBotProperties(
                parse_mode=ParseMode.HTML
            )
        )
        
        # Dispatcher
        dp = Dispatcher()
        
        # Зависимости передаём в handlers через DepsMiddleware (aiogram 3.24+ не поддерживает bot["key"])
        
        logger.info("✓ Bot and Dispatcher created")
        
    except Exception as e:
        logger.error(f"❌ Failed to create bot: {e}", exc_info=True)
        sys.exit(1)
    
    # 5. Регистрация middleware
    logger.info("\n[STEP 4/5] Registering middleware...")
    try:
        # Сначала зависимости (чтобы были в data для всех handlers)
        dp.message.middleware(DepsMiddleware(
            rag_pipeline=rag_pipeline,
            context_manager=rag_pipeline.context_manager,
            cache_manager=rag_pipeline.cache_manager,
        ))
        # Затем rate limit, затем logging
        dp.message.middleware(RateLimitMiddleware(
            user_cooldown=3.0,  # 3 секунды между запросами
            max_concurrent=1     # 1 одновременный запрос (Freemium)
        ))
        dp.message.middleware(LoggingMiddleware())
        
        logger.info("✓ Middleware registered")
    except Exception as e:
        logger.error(f"❌ Failed to register middleware: {e}", exc_info=True)
        sys.exit(1)
    
    # 6. Регистрация handlers
    logger.info("\n[STEP 5/5] Registering handlers...")
    try:
        setup_handlers(dp)
        logger.info("✓ Handlers registered")
    except Exception as e:
        logger.error(f"❌ Failed to register handlers: {e}", exc_info=True)
        sys.exit(1)
    
    # 7. Запуск бота
    logger.info("\n" + "=" * 70)
    logger.info("✅ BOT IS READY - STARTING POLLING")
    logger.info("=" * 70 + "\n")
    
    print("\n" + "=" * 70)
    print("✅ BOT IS RUNNING!")
    print("=" * 70)
    print("\nPress Ctrl+C to stop the bot\n")
    
    try:
        # Удаляем webhook (если был установлен)
        await bot.delete_webhook(drop_pending_updates=True)
        
        # Запускаем polling
        await dp.start_polling(
            bot,
            allowed_updates=dp.resolve_used_update_types()
        )
        
    except KeyboardInterrupt:
        logger.info("\n👋 Bot stopped by user (Ctrl+C)")
    except Exception as e:
        logger.error(f"\n❌ Bot crashed: {e}", exc_info=True)
    finally:
        # Graceful shutdown
        logger.info("Shutting down...")
        
        # Очистка ресурсов
        await bot.session.close()
        
        logger.info("=" * 70)
        logger.info("✅ BOT STOPPED")
        logger.info("=" * 70)


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!\n")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}\n")
        sys.exit(1)
