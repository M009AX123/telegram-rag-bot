"""
Тест GigaChat клиента
"""
import asyncio
import logging
from llm import create_gigachat_client_from_config

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

async def test_gigachat():
    print("=" * 70)
    print("ТЕСТИРОВАНИЕ GIGACHAT CLIENT")
    print("=" * 70)

    # Создание клиента (синхронная функция)
    print("\n[1] Создание клиента...")
    client = create_gigachat_client_from_config()

    # Тест Chat Completion
    print("\n[2] Тест Chat Completion...")
    try:
        response = await client.chat_completion(
            messages=[{"role": "user", "content": "Что такое промпт-инженеринг? Ответь кратко."}],
            temperature=0.7,
            max_tokens=200,
        )
        print(f"Ответ: {response[:200]}...")
    except Exception as e:
        print(f"❌ Ошибка Chat Completion: {e}")

    # Тест Embeddings
    print("\n[3] Тест Embeddings...")
    try:
        embeddings = await client.get_embeddings(["Тестовый текст для эмбеддингов"])
        print(f"Размерность эмбеддинга: {len(embeddings[0])}")
    except Exception as e:
        print(f"❌ Ошибка Embeddings: {e}")

    # Закрытие клиента
    await client.close()

    print("\n" + "=" * 70)
    print("✅ ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_gigachat())
