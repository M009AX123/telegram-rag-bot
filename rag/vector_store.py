"""
Pinecone Vector Store для RAG системы.

Управляет хранением и поиском векторных представлений документов.
"""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

logger = logging.getLogger(__name__)


class PineconeVectorStore:
    """
    Асинхронный клиент для работы с Pinecone Vector Database.

    Атрибуты:
        index_name: Название индекса Pinecone
        dimension: Размерность векторов (2048)
        metric: Метрика similarity (cosine)
    """

    def __init__(
        self,
        api_key: str,
        environment: str,
        index_name: str,
        dimension: int = 2048,
        metric: str = "cosine",
    ):
        """
        Инициализация Pinecone клиента.

        Args:
            api_key: Pinecone API ключ
            environment: Окружение (например, us-east-1)
            index_name: Название индекса
            dimension: Размерность векторов
            metric: Метрика similarity (cosine, euclidean, dotproduct)
        """
        self.api_key = api_key
        self.environment = environment
        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric

        # Инициализация Pinecone
        self.pc = Pinecone(api_key=api_key)

        # Подключение к индексу
        try:
            self.index = self.pc.Index(index_name)
            logger.info(f"✓ Подключено к индексу: {index_name}")

            # Проверка размерности
            stats = self.index.describe_index_stats()
            logger.info(f"  Векторов в индексе: {stats.get('total_vector_count', 0)}")

        except Exception as e:
            logger.error(f"❌ Ошибка подключения к индексу {index_name}: {e}")
            raise

    async def upsert_documents(
        self,
        embeddings: List[List[float]],
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 100,
        show_progress: bool = True,
    ) -> Dict[str, int]:
        """
        Загрузка документов в Pinecone.

        Args:
            embeddings: Список векторов (N x 2048)
            texts: Список текстов документов
            metadatas: Список метаданных (опционально)
            batch_size: Размер батча для upsert
            show_progress: Показывать progress bar

        Returns:
            Статистика загрузки: {"upserted": count, "failed": count}

        Raises:
            ValueError: Если размеры списков не совпадают
        """
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Размеры не совпадают: embeddings={len(embeddings)}, " f"texts={len(texts)}"
            )

        if metadatas and len(metadatas) != len(texts):
            raise ValueError(
                f"Размеры не совпадают: metadatas={len(metadatas)}, " f"texts={len(texts)}"
            )

        logger.info(
            f"Загрузка {len(embeddings)} документов в Pinecone " f"(батчи по {batch_size})..."
        )

        upserted_count = 0
        failed_count = 0

        # Подготовка векторов для upsert
        vectors = []
        for i, (embedding, text) in enumerate(zip(embeddings, texts)):
            vector_id = str(uuid.uuid4())

            # Формирование метаданных
            metadata = {
                "text": text[:1000],  # Ограничение Pinecone на размер метаданных
                "timestamp": datetime.now().isoformat(),
                "index": i,
            }

            # Добавление кастомных метаданных
            if metadatas and i < len(metadatas):
                metadata.update(metadatas[i])

            vectors.append({"id": vector_id, "values": embedding, "metadata": metadata})

        # Upsert батчами
        batches = [vectors[i : i + batch_size] for i in range(0, len(vectors), batch_size)]

        iterator = tqdm(batches, desc="Upsert batches") if show_progress else batches

        for batch in iterator:
            try:
                # Синхронный вызов Pinecone API (обернем в async)
                await asyncio.to_thread(self.index.upsert, vectors=batch)
                upserted_count += len(batch)

            except Exception as e:
                logger.error(f"Ошибка upsert батча: {e}")
                failed_count += len(batch)

        logger.info(
            f"✓ Загрузка завершена: {upserted_count} успешно, " f"{failed_count} ошибок"
        )

        return {"upserted": upserted_count, "failed": failed_count}

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        filter: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Поиск похожих документов.

        Args:
            query_embedding: Вектор запроса (2048 dim)
            top_k: Количество результатов
            filter: Фильтр по метаданным (опционально)
            include_metadata: Включать ли метаданные в результаты

        Returns:
            Список результатов с полями:
            - id: ID вектора
            - score: Similarity score
            - text: Текст документа
            - metadata: Метаданные (если include_metadata=True)
        """
        logger.debug(f"Поиск в Pinecone: top_k={top_k}, filter={filter}")

        try:
            # Синхронный вызов обернут в async
            results = await asyncio.to_thread(
                self.index.query,
                vector=query_embedding,
                top_k=top_k,
                filter=filter,
                include_metadata=include_metadata,
            )

            # Форматирование результатов
            formatted_results = []

            for match in results.get("matches", []):
                result = {
                    "id": match.get("id"),
                    "score": match.get("score"),
                }

                if include_metadata and "metadata" in match:
                    metadata = match["metadata"]
                    result["text"] = metadata.get("text", "")
                    result["metadata"] = metadata

                formatted_results.append(result)

            logger.debug(f"✓ Найдено {len(formatted_results)} результатов")

            return formatted_results

        except Exception as e:
            logger.error(f"Ошибка поиска в Pinecone: {e}")
            return []

    async def delete_vectors(
        self,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None,
        delete_all: bool = False,
    ) -> bool:
        """
        Удаление векторов из индекса.

        Args:
            ids: Список ID для удаления
            filter: Фильтр по метаданным
            delete_all: Удалить все векторы (опасно!)

        Returns:
            True если успешно, False otherwise
        """
        try:
            if delete_all:
                logger.warning("⚠️ Удаление ВСЕХ векторов из индекса...")
                await asyncio.to_thread(self.index.delete, delete_all=True)
                logger.info("✓ Все векторы удалены")
                return True

            elif ids:
                logger.info(f"Удаление {len(ids)} векторов...")
                await asyncio.to_thread(self.index.delete, ids=ids)
                logger.info("✓ Векторы удалены")
                return True

            elif filter:
                logger.info(f"Удаление векторов по фильтру: {filter}")
                await asyncio.to_thread(self.index.delete, filter=filter)
                logger.info("✓ Векторы удалены")
                return True

            else:
                logger.warning("Не указаны параметры для удаления")
                return False

        except Exception as e:
            logger.error(f"Ошибка удаления векторов: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики индекса.

        Returns:
            Словарь со статистикой:
            - index_name: название индекса
            - dimension: размерность векторов
            - total_vectors: количество векторов
            - index_fullness: заполненность (0.0-1.0)
        """
        try:
            stats = await asyncio.to_thread(self.index.describe_index_stats)

            return {
                "index_name": self.index_name,
                "dimension": self.dimension,
                "total_vectors": stats.get("total_vector_count", 0),
                "index_fullness": stats.get("index_fullness", 0.0),
                "namespaces": stats.get("namespaces", {}),
            }

        except Exception as e:
            logger.error(f"Ошибка получения статистики: {e}")
            return {
                "index_name": self.index_name,
                "dimension": self.dimension,
                "total_vectors": 0,
                "error": str(e),
            }

    async def check_connection(self) -> bool:
        """
        Проверка подключения к Pinecone.

        Returns:
            True если подключение работает
        """
        try:
            await self.get_stats()
            return True
        except Exception:
            return False

    def get_index_info(self) -> Dict[str, Any]:
        """
        Получение информации об индексе.

        Returns:
            Словарь с информацией об индексе
        """
        return {
            "index_name": self.index_name,
            "environment": self.environment,
            "dimension": self.dimension,
            "metric": self.metric,
        }


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


async def create_pinecone_store_from_config() -> PineconeVectorStore:
    """
    Создание PineconeVectorStore из конфигурации.

    Returns:
        Инициализированный PineconeVectorStore
    """
    from config import (
        PINECONE_API_KEY,
        PINECONE_ENVIRONMENT,
        PINECONE_INDEX_NAME,
        PINECONE_DIMENSION,
    )

    store = PineconeVectorStore(
        api_key=PINECONE_API_KEY,
        environment=PINECONE_ENVIRONMENT,
        index_name=PINECONE_INDEX_NAME,
        dimension=PINECONE_DIMENSION,
    )

    # Проверка подключения
    logger.info("Проверка подключения к Pinecone...")
    if await store.check_connection():
        logger.info("✓ Pinecone подключен и готов к работе")

        # Вывод статистики
        stats = await store.get_stats()
        logger.info(f"  Векторов в индексе: {stats['total_vectors']}")
    else:
        logger.warning("⚠️ Проблемы с подключением к Pinecone")

    return store


async def ensure_index_exists(
    api_key: str,
    index_name: str,
    dimension: int = 2048,
    metric: str = "cosine",
    cloud: str = "aws",
    region: str = "us-east-1",
) -> bool:
    """
    Проверка существования индекса и создание при необходимости.

    Args:
        api_key: Pinecone API ключ
        index_name: Название индекса
        dimension: Размерность векторов
        metric: Метрика similarity
        cloud: Облачный провайдер
        region: Регион

    Returns:
        True если индекс существует или создан
    """
    pc = Pinecone(api_key=api_key)

    # Проверка существования
    existing_indexes = pc.list_indexes()

    if index_name in [idx.name for idx in existing_indexes]:
        logger.info(f"✓ Индекс '{index_name}' уже существует")
        return True

    # Создание нового индекса
    logger.info(f"Создание нового индекса '{index_name}'...")

    try:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

        logger.info(f"✓ Индекс '{index_name}' создан")
        return True

    except Exception as e:
        logger.error(f"❌ Ошибка создания индекса: {e}")
        return False
