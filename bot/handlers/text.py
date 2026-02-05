"""
Обработчик текстовых сообщений от пользователей.

Обрабатывает все текстовые запросы через RAG pipeline.
"""

import logging
from aiogram import Router, F
from aiogram.types import Message
from aiogram.enums import ParseMode, ChatAction

logger = logging.getLogger(__name__)

# Создаем router для текстовых сообщений
router = Router(name="text_messages")


@router.message(F.text)
async def handle_text_message(
    message: Message,
    rag_pipeline=None,
    context_manager=None,
):
    """
    Обработчик текстовых сообщений.

    Workflow:
    1. Показать "typing..." индикатор
    2. Отправить запрос в RAG pipeline
    3. Добавить сообщения в контекст
    4. Отправить ответ пользователю
    """
    user_id = message.from_user.id
    query_text = message.text

    logger.info(f"User {user_id} sent message: {query_text[:100]}...")

    # Зависимости приходят из DepsMiddleware через data

    if not rag_pipeline:
        await message.answer(
            "⚠️ Система временно недоступна. Попробуйте позже.",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        # Показываем "typing..." индикатор
        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

        # Добавляем сообщение пользователя в контекст
        if context_manager:
            await context_manager.add_message(user_id, "user", query_text)

        # Обрабатываем запрос через RAG pipeline
        result = await rag_pipeline.query(
            user_id=user_id,
            query_text=query_text,
            use_cache=True,
            use_context=True,
            top_k=3,
        )

        answer = result["answer"]
        from_cache = result["from_cache"]
        latency_ms = result["latency_ms"]
        sources = result.get("sources", [])

        # Добавляем ответ в контекст
        if context_manager:
            await context_manager.add_message(user_id, "assistant", answer)

        # Формируем ответ
        response_text = answer

        # Добавляем источники (если есть)
        if sources:
            response_text += "\n\n<b>📚 Источники:</b>\n"
            for source in sources[:3]:  # Максимум 3 источника
                # Убираем расширение .rtf
                source_name = source.replace(".rtf", "").replace(".rtfd", "")
                response_text += f"-  {source_name}\n"

        # Добавляем метаинформацию в footer (для debug)
        footer = ""
        if from_cache:
            footer += "💾 Из кэша"
        else:
            footer += f"⏱ {latency_ms}ms"

        if footer:
            response_text += f"\n\n<i>{footer}</i>"

        # Отправляем ответ
        await message.answer(response_text, parse_mode=ParseMode.HTML)

        logger.info(
            f"Response sent to user {user_id}: "
            f"from_cache={from_cache}, latency={latency_ms}ms"
        )

    except Exception as e:
        logger.error(f"Error processing message from user {user_id}: {e}", exc_info=True)

        await message.answer(
            "⚠️ Произошла ошибка при обработке запроса.\n"
            "Попробуйте переформулировать вопрос или повторите позже.",
            parse_mode=ParseMode.HTML,
        )


@router.message(F.photo | F.video | F.document)
async def handle_unsupported_content(message: Message):
    """
    Обработчик неподдерживаемых типов контента.
    """
    user_id = message.from_user.id
    content_type = message.content_type

    logger.info(f"User {user_id} sent unsupported content: {content_type}")

    await message.answer(
        "ℹ️ Я пока поддерживаю только текстовые сообщения.\n\n"
        "Напишите ваш вопрос текстом, и я постараюсь помочь! 📝",
        parse_mode=ParseMode.HTML,
    )
