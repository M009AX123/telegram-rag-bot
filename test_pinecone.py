"""
Тест Pinecone Vector Store
"""
import asyncio
import logging
from rag import create_pinecone_store_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_pinecone():
    print("=" * 70)
    print("ТЕСТ PINECONE VECTOR STORE")
    print("=" * 70)

    # Инициализация
    print("\n[1] Подключение к Pinecone...")
    store = await create_pinecone_store_from_config()
    print(f"✓ Подключено к индексу: {store.index_name}")

    # Получение статистики
    print("\n[2] Статистика индекса...")
    stats = await store.get_stats()
    print(f"  Индекс: {stats['index_name']}")
    print(f"  Размерность: {stats['dimension']}")
    print(f"  Векторов: {stats['total_vectors']}")
    print(f"  Заполненность: {stats['index_fullness']:.2%}")

    # Тестовый upsert (небольшой)
    print("\n[3] Тест upsert документов...")
    test_embeddings = [
        [0.1] * 2048,  # Фейковые векторы для теста
        [0.2] * 2048,
        [0.3] * 2048,
    ]
    test_texts = [
        "Тестовый документ 1",
        "Тестовый документ 2",
        "Тестовый документ 3",
    ]
    test_metadata = [
        {"source": "test", "type": "example"},
        {"source": "test", "type": "example"},
        {"source": "test", "type": "example"},
    ]

    result = await store.upsert_documents(
        embeddings=test_embeddings,
        texts=test_texts,
        metadatas=test_metadata,
        show_progress=False,
    )
    print(f"✓ Загружено: {result['upserted']} документов")

    # Тест поиска
    print("\n[4] Тест поиска...")
    query_embedding = [0.15] * 2048  # Похож на первый вектор
    results = await store.search(query_embedding=query_embedding, top_k=2)
    print(f"✓ Найдено {len(results)} результатов:")
    for i, res in enumerate(results, 1):
        print(f"  {i}. Score: {res['score']:.4f}, Text: {res['text'][:50]}...")

    # Очистка тестовых данных (опционально)
    # print("\n[5] Очистка тестовых данных...")
    # await store.delete_vectors(filter={"source": "test"})

    print("\n" + "=" * 70)
    print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_pinecone())
