"""
Обработчик голосовых сообщений.

Voice Pipeline:
1. Скачивание голосового сообщения от пользователя
2. GigaChat Speech-to-Text (аудио → текст)
3. RAG обработка текста (как обычный запрос)
4. GigaChat Text-to-Speech (текст → аудио)
5. Отправка голосового ответа пользователю
"""

import logging
from pathlib import Path

from aiogram import Router, F
from aiogram.types import Message, BufferedInputFile
from aiogram.enums import ParseMode, ChatAction

from config import DATA_DIR

logger = logging.getLogger(__name__)

# Создаем router для голосовых сообщений
router = Router(name="voice_messages")

# Временная директория для аудио файлов
TEMP_AUDIO_DIR = DATA_DIR / "temp_audio"
TEMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)


@router.message(F.voice)
async def handle_voice_message(
    message: Message,
    rag_pipeline=None,
    context_manager=None,
):
    """
    Обработчик голосовых сообщений.

    Workflow:
    1. Скачать .ogg файл от Telegram
    2. Конвертировать в подходящий формат (если нужно)
    3. GigaChat STT: аудио → текст
    4. RAG обработка текста
    5. GigaChat TTS: текст → аудио
    6. Отправить голосовой ответ
    """
    user_id = message.from_user.id
    voice_file_id = message.voice.file_id
    voice_duration = message.voice.duration

    logger.info(
        f"User {user_id} sent voice message: "
        f"file_id={voice_file_id}, duration={voice_duration}s"
    )

    # Зависимости приходят из DepsMiddleware через data
    if not rag_pipeline:
        await message.answer(
            "⚠️ Система временно недоступна.",
            parse_mode=ParseMode.HTML,
        )
        return

    # Проверка длины голосового сообщения
    if voice_duration > 60:
        await message.answer(
            "⚠️ Голосовое сообщение слишком длинное (>60 сек).\n"
            "Пожалуйста, отправьте более короткое сообщение.",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        # Показываем индикатор "запись голосового..."
        await message.bot.send_chat_action(message.chat.id, ChatAction.RECORD_VOICE)

        # 1. Скачивание голосового сообщения
        logger.info(f"[1/5] Downloading voice message for user {user_id}...")

        voice_file = await message.bot.get_file(voice_file_id)
        voice_path = TEMP_AUDIO_DIR / f"voice_{user_id}_{message.message_id}.ogg"

        await message.bot.download_file(voice_file.file_path, voice_path)

        logger.info(f"✓ Voice downloaded: {voice_path.name}")

        # 2. Speech-to-Text через GigaChat
        logger.info("[2/5] Speech-to-Text conversion...")

        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

        gigachat_client = rag_pipeline.gigachat_client

        # Читаем аудио файл
        with open(voice_path, "rb") as audio_file:
            audio_bytes = audio_file.read()

        # GigaChat STT
        text_from_speech = await gigachat_client.speech_to_text(
            audio_data=audio_bytes,
            audio_format="ogg",
        )

        logger.info(f"✓ STT result: {text_from_speech[:100]}...")

        # Отправляем пользователю распознанный текст (для прозрачности)
        await message.answer(
            f"🎤 <b>Распознано:</b>\n<i>{text_from_speech}</i>",
            parse_mode=ParseMode.HTML,
        )

        # Добавляем в контекст
        if context_manager:
            await context_manager.add_message(user_id, "user", text_from_speech)

        # 3. RAG обработка текста
        logger.info("[3/5] Processing through RAG pipeline...")

        await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

        result = await rag_pipeline.query(
            user_id=user_id,
            query_text=text_from_speech,
            use_cache=True,
            use_context=True,
            top_k=3,
        )

        answer_text = result["answer"]
        from_cache = result["from_cache"]
        sources = result.get("sources", [])

        logger.info(f"✓ RAG answer ready: {len(answer_text)} chars, from_cache={from_cache}")

        # Добавляем ответ в контекст
        if context_manager:
            await context_manager.add_message(user_id, "assistant", answer_text)

        # Отправляем текстовый ответ (пока генерируется аудио)
        text_response = answer_text

        if sources:
            text_response += "\n\n<b>📚 Источники:</b>\n"
            for source in sources[:3]:
                source_name = source.replace(".rtf", "").replace(".rtfd", "")
                text_response += f"-  {source_name}\n"

        await message.answer(text_response, parse_mode=ParseMode.HTML)

        # 4. Text-to-Speech через GigaChat
        logger.info("[4/5] Text-to-Speech conversion...")

        await message.bot.send_chat_action(message.chat.id, ChatAction.RECORD_VOICE)

        # Ограничиваем длину текста для TTS (GigaChat лимит ~1000 символов)
        tts_text = answer_text[:1000] if len(answer_text) > 1000 else answer_text

        # GigaChat TTS (без параметра voice — в текущем API его нет)
        audio_response = await gigachat_client.text_to_speech(text=tts_text)

        logger.info(f"✓ TTS generated: {len(audio_response)} bytes")

        # 5. Отправка голосового ответа
        logger.info("[5/5] Sending voice response...")

        voice_input_file = BufferedInputFile(
            file=audio_response,
            filename=f"answer_{user_id}_{message.message_id}.ogg",
        )

        await message.answer_voice(
            voice=voice_input_file,
            caption="🎤 Голосовой ответ",
        )

        logger.info(f"✓ Voice response sent to user {user_id}")

        # Очистка временного файла
        try:
            voice_path.unlink()
        except Exception as e:
            logger.warning(f"Failed to delete temp file: {e}")

    except Exception as e:
        logger.error(
            f"Error processing voice message from user {user_id}: {e}",
            exc_info=True,
        )

        await message.answer(
            "⚠️ Произошла ошибка при обработке голосового сообщения.\n"
            "Попробуйте отправить текстовое сообщение или повторите позже.",
            parse_mode=ParseMode.HTML,
        )


@router.message(F.audio)
async def handle_audio_message(message: Message):
    """
    Обработчик аудио файлов (не голосовые сообщения).
    """
    user_id = message.from_user.id
    logger.info(f"User {user_id} sent audio file")

    await message.answer(
        "🎵 <b>Аудио файлы</b>\n\n"
        "Я поддерживаю только голосовые сообщения (🎤 кнопка в Telegram).\n\n"
        "Аудио файлы (.mp3, .wav и т.д.) пока не поддерживаются.",
        parse_mode=ParseMode.HTML,
    )


@router.message(F.video_note)
async def handle_video_note(message: Message):
    """
    Обработчик видео-сообщений (кружки).
    """
    user_id = message.from_user.id
    logger.info(f"User {user_id} sent video note")

    await message.answer(
        "📹 <b>Видео-сообщения</b>\n\n"
        "Видео-сообщения (кружки) пока не поддерживаются.\n\n"
        "Используйте:\n"
        "-  📝 Текстовые сообщения\n"
        "-  🎤 Голосовые сообщения",
        parse_mode=ParseMode.HTML,
    )
