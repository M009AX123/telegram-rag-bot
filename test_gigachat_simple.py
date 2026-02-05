"""
Упрощенный тест GigaChat клиента для Freemium
"""
import asyncio
import logging
from llm import create_gigachat_client_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_gigachat_freemium():
    print("=" * 70)
    print("ТЕСТ GIGACHAT CLIENT (FREEMIUM)")
    print("=" * 70)

    # Создание клиента (синхронная функция)
    print("\n[1] Создание клиента...")
    client = create_gigachat_client_from_config()
    print("✓ Клиент создан")

    # Тест Chat с базовой моделью
    print("\n[2] Тест Chat (модель: GigaChat)...")
    try:
        response = await client.chat_completion(
            messages=[{"role": "user", "content": "Привет! Ответь одним словом: работаешь?"}],
            max_tokens=50,
        )
        print(f"✓ Ответ получен: {response}")
    except Exception as e:
        print(f"✗ Ошибка Chat: {e}")

    # Тест Embeddings (с fallback)
    print("\n[3] Тест Embeddings (с fallback)...")
    try:
        embeddings = await client.get_embeddings(["Тестовый текст"])
        print(f"✓ Embeddings созданы: {len(embeddings[0])} dimensions")
    except Exception as e:
        print(f"✗ Ошибка Embeddings: {e}")

    # Закрытие клиента
    await client.close()

    print("\n" + "=" * 70)
    print("ТЕСТ ЗАВЕРШЕН")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_gigachat_freemium())
