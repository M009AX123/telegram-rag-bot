"""
Тест полного RAG Pipeline
"""
import asyncio
import logging
from rag import create_rag_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

async def test_rag_pipeline():
    print("\n" + "=" * 70)
    print("ТЕСТ RAG PIPELINE")
    print("=" * 70)

    # Создание и инициализация pipeline
    print("\n[ЭТАП 1] Инициализация RAG Pipeline...")
    pipeline = await create_rag_pipeline()

    # Проверка: загружены ли документы
    print("\n[ЭТАП 2] Проверка загрузки документов...")
    await pipeline.ingest_documents(force_reload=False)

    # Тестовые запросы
    test_user_id = 123456789
    test_queries = [
        "Что такое Chain-of-Thought промптинг?",
        "Расскажи про Few-Shot Learning",
        "Как работает ReAct промптинг?",
        "Что такое Chain-of-Thought промптинг?",  # Повтор для теста кэша
    ]

    print("\n[ЭТАП 3] Обработка тестовых запросов...")

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'─'*70}")
        print(f"ЗАПРОС {i}/{len(test_queries)}: {query}")
        print(f"{'─'*70}")

        result = await pipeline.query(
            user_id=test_user_id,
            query_text=query,
            use_cache=True,
            use_context=True,
            top_k=3,
        )

        print(f"\n📊 РЕЗУЛЬТАТ:")
        print(f"  Из кэша: {'✓' if result['from_cache'] else '✗'}")
        print(f"  Latency: {result['latency_ms']}ms")
        print(f"  Источников: {len(result['sources'])}")
        print(f"  Документов: {len(result['context_docs'])}")
        print(f"\n💬 ОТВЕТ:")
        answer_preview = result["answer"][:300]
        print(f"  {answer_preview}{'...' if len(result['answer']) > 300 else ''}")

        if result["sources"]:
            print(f"\n📚 ИСТОЧНИКИ:")
            for source in result["sources"]:
                print(f"    - {source}")

        # Добавляем сообщения в контекст
        await pipeline.context_manager.add_message(test_user_id, "user", query)
        await pipeline.context_manager.add_message(
            test_user_id, "assistant", result["answer"]
        )

        # Пауза между запросами
        if i < len(test_queries):
            await asyncio.sleep(1)

    # Статистика
    print(f"\n{'='*70}")
    print("СТАТИСТИКА СИСТЕМЫ")
    print(f"{'='*70}")

    stats = await pipeline.get_stats()

    print(f"\n📈 Pipeline:")
    print(f"  Всего запросов: {stats['pipeline']['total_queries']}")
    print(f"  Cache hits: {stats['pipeline']['cache_hits']}")
    print(f"  Hit rate: {stats['pipeline']['cache_hit_rate']}%")
    print(f"  Средний latency: {stats['pipeline']['avg_latency_ms']}ms")

    print(f"\n🗄️ Vector Store:")
    print(f"  Векторов: {stats['vector_store']['total_vectors']}")
    print(f"  Dimension: {stats['vector_store']['dimension']}")

    print(f"\n💾 Cache:")
    print(f"  Записей: {stats['cache']['valid_entries']}")
    print(f"  Hit rate: {stats['cache']['hit_rate']}%")

    print(f"\n💬 Context:")
    print(f"  Активных пользователей: {stats['context']['active_users']}")
    print(f"  Всего сообщений: {stats['context']['total_messages']}")

    print(f"\n{'='*70}")
    print("✅ ВСЕ ТЕСТЫ ЗАВЕРШЕНЫ")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    asyncio.run(test_rag_pipeline())
