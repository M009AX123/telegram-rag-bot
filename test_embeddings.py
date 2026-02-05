"""
Тест модуля эмбеддингов с PCA редукцией
"""
import asyncio
import logging
from llm import create_gigachat_client_from_config, create_embedding_manager_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_embeddings_with_pca():
    print("=" * 70)
    print("ТЕСТ EMBEDDINGS С PCA РЕДУКЦИЕЙ")
    print("=" * 70)

    # Создание клиентов
    print("\n[1] Инициализация...")
    gigachat_client = create_gigachat_client_from_config()  # Синхронная функция
    embedding_manager = await create_embedding_manager_from_config(gigachat_client)

    # Тестовые тексты для обучения PCA
    training_texts = [
        f"Тестовый документ номер {i} для обучения PCA модели."
        for i in range(3000)  # Минимум 2048 для PCA
    ]

    print(f"\n[2] Обучение PCA на {len(training_texts)} текстах...")
    print("    (это займет 2-3 минуты)...")
    variance_ratio = await embedding_manager.train_pca(training_texts)
    print(f"✓ PCA обучена, variance ratio: {variance_ratio:.4f}")

    # Создание эмбеддингов с редукцией
    print("\n[3] Создание эмбеддингов с PCA редукцией...")
    test_texts = ["Промпт-инженеринг", "Chain-of-Thought", "Few-Shot Learning"]
    embeddings_2048 = await embedding_manager.create_embeddings(
        test_texts, reduce_dim=True
    )
    print(
        f"✓ Создано {len(embeddings_2048)} эмбеддингов x {len(embeddings_2048[0])} dimensions"
    )

    # Проверка размерности
    assert len(embeddings_2048[0]) == 2048, "Размерность должна быть 2048!"

    # Закрытие клиента
    await gigachat_client.close()

    print("\n" + "=" * 70)
    print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_embeddings_with_pca())
