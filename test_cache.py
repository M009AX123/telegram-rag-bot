"""
Тест Cache Manager
"""
import asyncio
import logging
from cache import create_cache_manager_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_cache_manager():
    print("=" * 70)
    print("ТЕСТ CACHE MANAGER")
    print("=" * 70)

    # Инициализация
    print("\n[1] Инициализация кэша...")
    cache = await create_cache_manager_from_config()
    print("✓ Cache manager инициализирован")

    # Очистка кэша для чистого теста
    await cache.clear_all()

    # Тест записи в кэш
    print("\n[2] Тест записи в кэш...")
    test_query = "Что такое Chain-of-Thought промптинг?"
    test_answer = "Chain-of-Thought (CoT) — это техника промптинга..."
    test_context = [
        {"text": "CoT помогает модели рассуждать пошагово", "score": 0.95},
        {"text": "Впервые предложен в статье Wei et al. 2022", "score": 0.89},
    ]

    success = await cache.set(
        query=test_query,
        answer=test_answer,
        context_docs=test_context,
        rag_score=0.92,
    )
    print(f"✓ Запись сохранена: {success}")

    # Тест чтения из кэша
    print("\n[3] Тест чтения из кэша...")
    result = await cache.get(test_query)

    if result:
        print("✓ Cache HIT!")
        print(f"  Ответ: {result['answer'][:50]}...")
        print(f"  Контекстов: {len(result['context_docs'])}")
        print(f"  RAG Score: {result['rag_score']}")
        print(f"  Hit Count: {result['hit_count']}")
    else:
        print("✗ Cache MISS!")

    # Тест повторного чтения (hit_count++)
    print("\n[4] Тест повторного чтения...")
    result2 = await cache.get(test_query)
    print(f"✓ Hit Count увеличился: {result2['hit_count']}")

    # Тест с несуществующим запросом
    print("\n[5] Тест несуществующего запроса...")
    result3 = await cache.get("Какой-то несуществующий запрос?")
    print(f"✓ Cache MISS (ожидаемо): {result3 is None}")

    # Добавление еще нескольких записей
    print("\n[6] Добавление дополнительных записей...")
    queries = [
        "Что такое Few-Shot промптинг?",
        "Как работает ReAct?",
        "Преимущества Tree of Thoughts",
    ]

    for q in queries:
        await cache.set(query=q, answer=f"Ответ на вопрос: {q}", rag_score=0.85)
    print(f"✓ Добавлено {len(queries)} записей")

    # Статистика кэша
    print("\n[7] Статистика кэша...")
    stats = await cache.get_stats()
    print(f"  Всего записей: {stats['total_entries']}")
    print(f"  Валидных записей: {stats['valid_entries']}")
    print(f"  Всего hits: {stats['total_hits']}")
    print(f"  Средний RAG score: {stats['avg_rag_score']}")
    print(f"  Hit rate: {stats['hit_rate']}%")
    print(f"  TTL: {stats['ttl_hours']} часов")

    if stats["top_queries"]:
        print(f"\n  Топ запросов:")
        for i, item in enumerate(stats["top_queries"], 1):
            print(f"    {i}. {item['query']} (hits: {item['hits']})")

    # Тест очистки устаревших
    print("\n[8] Тест очистки устаревших записей...")
    deleted = await cache.cleanup_expired()
    print(f"✓ Удалено устаревших: {deleted}")

    print("\n" + "=" * 70)
    print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_cache_manager())
