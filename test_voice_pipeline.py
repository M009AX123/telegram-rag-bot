"""
Тест Voice Pipeline (STT/TTS)
"""
import asyncio
import logging
from pathlib import Path

from llm.gigachat_client import create_gigachat_client_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


async def test_voice_pipeline():
    print("\n" + "=" * 70)
    print("ТЕСТ VOICE PIPELINE (STT/TTS)")
    print("=" * 70)

    # Создание клиента (синхронная фабрика)
    print("\n[1] Инициализация GigaChat...")
    client = create_gigachat_client_from_config()
    print("✓ GigaChat готов")

    # Тест TTS (Text-to-Speech)
    print("\n[2] Тест Text-to-Speech...")
    test_text = "Привет! Это тест синтеза речи через GigaChat API."

    try:
        audio_data = await client.text_to_speech(
            text=test_text,
            voice="Наталья",
        )

        print(f"✓ TTS успешно: {len(audio_data)} bytes")

        # Сохраняем для проверки
        output_path = Path("data/test_tts_output.ogg")
        output_path.parent.mkdir(exist_ok=True)

        with open(output_path, "wb") as f:
            f.write(audio_data)

        print(f"✓ Аудио сохранено: {output_path}")
        print("  Прослушайте файл, чтобы проверить качество")

    except Exception as e:
        print(f"✗ TTS ошибка: {e}")

    # Тест STT (Speech-to-Text)
    print("\n[3] Тест Speech-to-Text...")
    print("  ⚠️ Для этого теста нужен аудио файл")
    print("  Создайте голосовое сообщение в Telegram боте")

    # Если есть тестовый файл
    test_audio_path = Path("data/test_voice.ogg")

    if test_audio_path.exists():
        try:
            with open(test_audio_path, "rb") as f:
                audio_bytes = f.read()

            text_result = await client.speech_to_text(
                audio_data=audio_bytes,
                audio_format="ogg",
            )

            print("✓ STT успешно:")
            print(f"  Распознано: {text_result}")

        except Exception as e:
            print(f"✗ STT ошибка: {e}")
    else:
        print("  ℹ️ Тестовый файл не найден, пропускаем STT тест")

    print("\n" + "=" * 70)
    print("✅ ТЕСТ ЗАВЕРШЕН")
    print("=" * 70)
    print("\nТеперь можете протестировать голосовые сообщения в боте!")


if __name__ == "__main__":
    asyncio.run(test_voice_pipeline())
