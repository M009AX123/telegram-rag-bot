"""
Обработчики команд для Telegram бота.

Команды:
- /start - приветствие и инструкции
- /help - справка по использованию
- /clear - очистка контекста диалога
- /stats - статистика системы
"""

import logging
from aiogram import Router, F
from aiogram.filters import Command
from aiogram.types import Message
from aiogram.enums import ParseMode

logger = logging.getLogger(__name__)

# Создаем router для команд
router = Router(name="commands")


@router.message(Command("start"))
async def cmd_start(message: Message):
    """
    Обработчик команды /start.

    Приветствует пользователя и показывает инструкции.
    """
    user_id = message.from_user.id
    username = message.from_user.username or message.from_user.first_name

    logger.info(f"User {user_id} ({username}) started bot")

    welcome_text = f"""👋 Привет, <b>{username}</b>!

Я — RAG-ассистент по промпт-инженерингу. Помогу разобраться в техниках работы с языковыми моделями.

<b>🎯 Что я умею:</b>
-  Отвечать на вопросы о промпт-инженеринге
-  Объяснять техники: CoT, Few-Shot, ReAct и др.
-  Давать практические примеры
-  Помнить контекст диалога

<b>💡 Примеры вопросов:</b>
-  Что такое Chain-of-Thought промптинг?
-  Расскажи про Few-Shot Learning
-  Как работает ReAct промптинг?
-  В чем разница между Zero-Shot и Few-Shot?

<b>📚 База знаний:</b>
-  10+ документов о техниках промптинга
-  Примеры и best practices
-  Актуальная информация 2024-2026

<b>⚙️ Команды:</b>
/help - справка по использованию
/clear - очистить историю диалога
/stats - статистика системы

Просто напиши свой вопрос! 🚀"""

    await message.answer(welcome_text, parse_mode=ParseMode.HTML)


@router.message(Command("help"))
async def cmd_help(message: Message):
    """
    Обработчик команды /help.

    Показывает справку по использованию бота.
    """
    user_id = message.from_user.id
    logger.info(f"User {user_id} requested help")

    help_text = """<b>📖 Справка по использованию</b>

<b>Как задавать вопросы:</b>
-  Пишите естественным языком
-  Можно задавать уточняющие вопросы
-  Бот помнит последние 5 пар сообщений
-  Используется контекст из базы знаний

<b>Примеры хороших вопросов:</b>
✅ "Объясни, что такое Chain-of-Thought"
✅ "Приведи пример Few-Shot промптинга"
✅ "В чем разница между CoT и ToT?"
✅ "Когда лучше использовать Zero-Shot?"

<b>Поддерживаемые форматы:</b>
📝 Текстовые сообщения
🎤 Голосовые сообщения (скоро)

<b>Технические детали:</b>
-  Модель: GigaChat
-  Векторная БД: Pinecone (2048 dim)
-  Кэширование: 24 часа
-  Контекст: последние 10 сообщений
-  RAG метрики: faithfulness, relevancy, precision

<b>⚙️ Команды:</b>
/start - начать работу
/help - эта справка
/clear - очистить контекст диалога
/stats - статистика работы системы

<b>🔧 Техническая поддержка:</b>
При ошибках или вопросах обращайтесь к администратору.

Приятного использования! 🚀"""

    await message.answer(help_text, parse_mode=ParseMode.HTML)


@router.message(Command("clear"))
async def cmd_clear(message: Message, context_manager=None):
    """
    Обработчик команды /clear.

    Очищает контекст диалога пользователя.
    """
    user_id = message.from_user.id

    # context_manager приходит из DepsMiddleware через data

    if context_manager:
        # Получаем текущий размер контекста
        old_size = await context_manager.get_context_size(user_id)

        # Очищаем контекст
        cleared = await context_manager.clear_context(user_id)

        if cleared:
            logger.info(f"User {user_id} cleared context ({old_size} messages)")

            await message.answer(
                f"✅ Контекст диалога очищен!\n\n"
                f"Удалено сообщений: {old_size}\n"
                f"Можем начать новый разговор 🔄",
                parse_mode=ParseMode.HTML,
            )
        else:
            await message.answer("ℹ️ Контекст уже пуст.", parse_mode=ParseMode.HTML)
    else:
        await message.answer("⚠️ Context manager недоступен.", parse_mode=ParseMode.HTML)


@router.message(Command("stats"))
async def cmd_stats(
    message: Message,
    rag_pipeline=None,
    context_manager=None,
):
    """
    Обработчик команды /stats.

    Показывает статистику работы RAG системы.
    """
    user_id = message.from_user.id
    logger.info(f"User {user_id} requested stats")

    # rag_pipeline и context_manager приходят из DepsMiddleware через data

    if not rag_pipeline:
        await message.answer("⚠️ Статистика недоступна")
        return

    # Показываем "typing..." пока собираем статистику
    await message.bot.send_chat_action(message.chat.id, "typing")

    try:
        # Получаем статистику
        stats = await rag_pipeline.get_stats()

        # Информация о текущем пользователе
        user_context_size = 0
        if context_manager:
            user_context_size = await context_manager.get_context_size(user_id)

        stats_text = f"""<b>📊 Статистика RAG системы</b>

<b>🔄 Pipeline:</b>
-  Всего запросов: {stats['pipeline']['total_queries']}
-  Cache hits: {stats['pipeline']['cache_hits']}
-  Hit rate: {stats['pipeline']['cache_hit_rate']}%
-  Средний latency: {stats['pipeline']['avg_latency_ms']:.0f}ms

<b>🗄️ Vector Store:</b>
-  Документов: {stats['vector_store']['total_vectors']}
-  Размерность: {stats['vector_store']['dimension']}
-  Индекс: {stats['vector_store']['index_name']}

<b>💾 Cache:</b>
-  Записей: {stats['cache']['valid_entries']}
-  Hit rate: {stats['cache']['hit_rate']}%
-  TTL: {stats['cache']['ttl_hours']} часов

<b>💬 Context:</b>
-  Активных пользователей: {stats['context']['active_users']}
-  Всего сообщений: {stats['context']['total_messages']}
-  Ваш контекст: {user_context_size} сообщений"""

        # Добавляем RAGAS статистику если есть
        if "ragas" in stats and stats["ragas"].get("total_evaluations", 0) > 0:
            ragas = stats["ragas"]
            stats_text += f"""

<b>📈 RAGAS метрики (последние 100):</b>
-  Оценок: {ragas['total_evaluations']}"""

            if "avg_scores" in ragas:
                avg = ragas["avg_scores"]
                stats_text += f"""
-  Faithfulness: {avg.get('faithfulness', 0):.3f}
-  Relevancy: {avg.get('answer_relevancy', 0):.3f}
-  Overall: {avg.get('overall_score', 0):.3f}"""

        stats_text += "\n\n<i>Обновлено: только что</i>"

        await message.answer(stats_text, parse_mode=ParseMode.HTML)

    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        await message.answer("⚠️ Ошибка при получении статистики", parse_mode=ParseMode.HTML)
