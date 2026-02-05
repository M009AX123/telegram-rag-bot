"""
Принудительная перезагрузка документов (с подробными логами)
"""
import asyncio
import logging
import sys
from rag.pipeline import create_rag_pipeline

# Настройка логирования с OUTPUT в консоль
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)  # Вывод в консоль
    ]
)
logger = logging.getLogger(__name__)


async def reload_documents():
    print("\n" + "=" * 70)
    print("ПРИНУДИТЕЛЬНАЯ ПЕРЕЗАГРУЗКА ДОКУМЕНТОВ")
    print("=" * 70 + "\n")
    print("⏳ Пожалуйста, подождите... Это может занять 5-10 минут.\n")

    try:
        # Создаем pipeline
        print("[1/6] Создание RAG Pipeline...")
        pipeline = await asyncio.wait_for(
            create_rag_pipeline(),
            timeout=120.0  # 2 минуты таймаут
        )
        print("✓ Pipeline создан\n")

        # Проверка текущего состояния
        print("[2/6] Проверка текущего состояния Pinecone...")
        stats = await pipeline.vector_store.get_stats()
        print(f"✓ Текущих векторов: {stats['total_vectors']}\n")

        if stats['total_vectors'] > 0:
            print("[3/6] Очистка индекса...")
            await pipeline.vector_store.delete_vectors(delete_all=True)
            print("✓ Индекс очищен\n")

            print("[3.5/6] Ожидание синхронизации Pinecone (5 сек)...")
            await asyncio.sleep(5)
            print("✓ Готово\n")

        # Перезагрузка документов
        print("[4/6] Загрузка и обработка документов...")
        print("     ⚠️ ЭТО САМАЯ ДОЛГАЯ ЧАСТЬ - не прерывайте процесс!\n")

        await pipeline.ingest_documents(force_reload=True)

        print("\n✓ Документы загружены\n")

        # Финальная проверка
        print("[5/6] Финальная проверка...")
        stats = await pipeline.vector_store.get_stats()
        print(f"✓ Векторов в индексе: {stats['total_vectors']}\n")

        # Тестовый поиск
        print("[6/6] Тестовый поиск...")
        test_query = "Chain-of-Thought"
        embedding = await pipeline.embedding_manager.create_embeddings(
            texts=[test_query],
            reduce_dim=True
        )
        results = await pipeline.vector_store.search(
            query_embedding=embedding[0],
            top_k=3
        )

        print(f"✓ Найдено документов: {len(results)}")
        if results:
            for i, doc in enumerate(results, 1):
                print(f"  {i}. Score: {doc['score']:.4f}, Source: {doc['metadata'].get('source', 'N/A')}")

        print("\n" + "=" * 70)
        print("✅ ПЕРЕЗАГРУЗКА УСПЕШНО ЗАВЕРШЕНА!")
        print("=" * 70)
        print("\nТеперь перезапустите бота: python main.py\n")

    except asyncio.TimeoutError:
        print("\n❌ ТАЙМАУТ! Операция заняла слишком много времени.")
        print("Проверьте:\n")
        print("1. Интернет соединение")
        print("2. GigaChat API доступен")
        print("3. Pinecone API доступен")
        print("4. .env файл с правильными ключами\n")

    except Exception as e:
        print(f"\n❌ ОШИБКА: {e}")
        logger.error(f"Критическая ошибка: {e}", exc_info=True)


if __name__ == "__main__":
    try:
        asyncio.run(reload_documents())
    except KeyboardInterrupt:
        print("\n\n⚠️ Прервано пользователем (Ctrl+C)\n")
