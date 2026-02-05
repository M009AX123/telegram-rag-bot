"""
Cache Manager для кэширования RAG запросов и ответов.

Использует SQLite для персистентного хранения с TTL.
"""

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite

logger = logging.getLogger(__name__)


class CacheManager:
    """
    Менеджер кэширования запросов с TTL.

    Атрибуты:
        db_path: Путь к SQLite базе данных
        ttl_hours: Время жизни кэша в часах
    """

    def __init__(self, db_path: Path, ttl_hours: int = 24):
        """
        Инициализация менеджера кэша.

        Args:
            db_path: Путь к SQLite базе
            ttl_hours: TTL в часах
        """
        self.db_path = db_path
        self.ttl_hours = ttl_hours
        self.ttl_delta = timedelta(hours=ttl_hours)

        logger.info(f"CacheManager инициализирован: {db_path}, TTL={ttl_hours}h")

    async def initialize(self):
        """Инициализация базы данных и создание таблиц."""
        # Создаем директорию если нужно
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        async with aiosqlite.connect(self.db_path) as db:
            # Создание таблицы кэша
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    query_hash TEXT PRIMARY KEY,
                    query_text TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    context_docs TEXT,
                    rag_score REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
                """
            )

            # Индекс на expires_at для быстрой очистки
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_expires_at 
                ON cache(expires_at)
                """
            )

            await db.commit()

        logger.info("✓ База данных кэша инициализирована")

        # Очистка устаревших записей при старте
        await self.cleanup_expired()

    def _generate_query_hash(self, query: str) -> str:
        """
        Генерация SHA-256 хеша для запроса.

        Args:
            query: Текст запроса

        Returns:
            Hex строка хеша
        """
        # Нормализация запроса (lowercase, strip)
        normalized = query.lower().strip()

        # SHA-256 хеш
        hash_obj = hashlib.sha256(normalized.encode("utf-8"))
        return hash_obj.hexdigest()

    async def get(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Получение закэшированного ответа.

        Args:
            query: Текст запроса

        Returns:
            Словарь с ответом или None если не найдено
            {
                "answer": str,
                "context_docs": List[Dict],
                "rag_score": float,
                "hit_count": int,
                "cached_at": str
            }
        """
        query_hash = self._generate_query_hash(query)

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            async with db.execute(
                """
                SELECT * FROM cache 
                WHERE query_hash = ? AND expires_at > ?
                """,
                (query_hash, datetime.now().isoformat()),
            ) as cursor:
                row = await cursor.fetchone()

                if row:
                    # Инкремент hit_count
                    await db.execute(
                        """
                        UPDATE cache 
                        SET hit_count = hit_count + 1 
                        WHERE query_hash = ?
                        """,
                        (query_hash,),
                    )
                    await db.commit()

                    # Парсинг JSON данных
                    context_docs = (
                        json.loads(row["context_docs"]) if row["context_docs"] else []
                    )

                    result = {
                        "answer": row["answer"],
                        "context_docs": context_docs,
                        "rag_score": row["rag_score"],
                        "hit_count": row["hit_count"] + 1,
                        "cached_at": row["created_at"],
                    }

                    logger.debug(
                        f"✓ Cache hit: {query[:50]}... " f"(hits: {result['hit_count']})"
                    )

                    return result

                else:
                    logger.debug(f"Cache miss: {query[:50]}...")
                    return None

    async def set(
        self,
        query: str,
        answer: str,
        context_docs: Optional[List[Dict]] = None,
        rag_score: Optional[float] = None,
    ) -> bool:
        """
        Сохранение запроса и ответа в кэш.

        Args:
            query: Текст запроса
            answer: Ответ системы
            context_docs: Список релевантных документов
            rag_score: Метрика качества RAG

        Returns:
            True если успешно сохранено
        """
        query_hash = self._generate_query_hash(query)
        expires_at = datetime.now() + self.ttl_delta

        # Сериализация context_docs
        context_docs_json = json.dumps(context_docs) if context_docs else None

        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    """
                    INSERT OR REPLACE INTO cache 
                    (query_hash, query_text, answer, context_docs, rag_score, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        query_hash,
                        query,
                        answer,
                        context_docs_json,
                        rag_score,
                        expires_at.isoformat(),
                    ),
                )
                await db.commit()

            logger.debug(
                f"✓ Cached: {query[:50]}... "
                f"(expires: {expires_at.strftime('%H:%M')})"
            )

            return True

        except Exception as e:
            logger.error(f"Ошибка сохранения в кэш: {e}")
            return False

    async def cleanup_expired(self) -> int:
        """
        Удаление устаревших записей из кэша.

        Returns:
            Количество удаленных записей
        """
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute(
                    """
                    DELETE FROM cache 
                    WHERE expires_at <= ?
                    """,
                    (datetime.now().isoformat(),),
                )
                deleted_count = cursor.rowcount
                await db.commit()

            if deleted_count > 0:
                logger.info(f"✓ Удалено {deleted_count} устаревших записей из кэша")

            return deleted_count

        except Exception as e:
            logger.error(f"Ошибка очистки кэша: {e}")
            return 0

    async def clear_all(self) -> bool:
        """
        Полная очистка кэша (удаление всех записей).

        Returns:
            True если успешно
        """
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("DELETE FROM cache")
                await db.commit()

            logger.info("✓ Кэш полностью очищен")
            return True

        except Exception as e:
            logger.error(f"Ошибка полной очистки кэша: {e}")
            return False

    async def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики кэша.

        Returns:
            Словарь со статистикой:
            - total_entries: всего записей
            - expired_entries: устаревших записей
            - total_hits: суммарное количество попаданий
            - avg_rag_score: средний RAG score
            - hit_rate: процент попаданий (примерный)
        """
        try:
            async with aiosqlite.connect(self.db_path) as db:
                db.row_factory = aiosqlite.Row

                # Общее количество записей
                async with db.execute("SELECT COUNT(*) as count FROM cache") as cursor:
                    row = await cursor.fetchone()
                    total_entries = row["count"]

                # Устаревшие записи
                async with db.execute(
                    """
                    SELECT COUNT(*) as count FROM cache 
                    WHERE expires_at <= ?
                    """,
                    (datetime.now().isoformat(),),
                ) as cursor:
                    row = await cursor.fetchone()
                    expired_entries = row["count"]

                # Суммарные hits и средний score
                async with db.execute(
                    """
                    SELECT 
                        SUM(hit_count) as total_hits,
                        AVG(rag_score) as avg_score
                    FROM cache
                    """
                ) as cursor:
                    row = await cursor.fetchone()
                    total_hits = row["total_hits"] or 0
                    avg_score = row["avg_score"] or 0.0

                # Топ-5 популярных запросов
                top_queries = []
                async with db.execute(
                    """
                    SELECT query_text, hit_count 
                    FROM cache 
                    ORDER BY hit_count DESC 
                    LIMIT 5
                    """
                ) as cursor:
                    async for row in cursor:
                        top_queries.append(
                            {"query": row["query_text"][:50] + "...", "hits": row["hit_count"]}
                        )

                # Примерный hit rate (hits / total queries)
                valid_entries = total_entries - expired_entries
                hit_rate = (
                    (total_hits / (total_hits + valid_entries))
                    if (total_hits + valid_entries) > 0
                    else 0.0
                )

                return {
                    "total_entries": total_entries,
                    "valid_entries": valid_entries,
                    "expired_entries": expired_entries,
                    "total_hits": total_hits,
                    "avg_rag_score": round(avg_score, 4),
                    "hit_rate": round(hit_rate * 100, 2),
                    "top_queries": top_queries,
                    "ttl_hours": self.ttl_hours,
                }

        except Exception as e:
            logger.error(f"Ошибка получения статистики: {e}")
            return {"total_entries": 0, "error": str(e)}

    async def exists(self, query: str) -> bool:
        """
        Проверка наличия запроса в кэше.

        Args:
            query: Текст запроса

        Returns:
            True если запрос закэширован и не истек
        """
        result = await self.get(query)
        return result is not None


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


async def create_cache_manager_from_config() -> CacheManager:
    """
    Создание CacheManager из конфигурации.

    Returns:
        Инициализированный CacheManager
    """
    from config import CACHE_DB_PATH, CACHE_TTL_HOURS

    manager = CacheManager(db_path=CACHE_DB_PATH, ttl_hours=CACHE_TTL_HOURS)

    await manager.initialize()

    # Вывод статистики
    stats = await manager.get_stats()
    logger.info(
        f"Кэш статистика: {stats['valid_entries']} записей, "
        f"hit rate: {stats['hit_rate']:.1f}%"
    )

    return manager


async def schedule_cache_cleanup(
    cache_manager: CacheManager, interval_hours: int = 6
):
    """
    Периодическая очистка устаревшего кэша.

    Запускается в фоновом режиме.

    Args:
        cache_manager: Экземпляр CacheManager
        interval_hours: Интервал очистки в часах
    """
    logger.info(f"Запущена периодическая очистка кэша (каждые {interval_hours}h)")

    while True:
        try:
            await asyncio.sleep(interval_hours * 3600)

            deleted = await cache_manager.cleanup_expired()

            if deleted > 0:
                logger.info(f"Автоочистка: удалено {deleted} записей")

        except asyncio.CancelledError:
            logger.info("Периодическая очистка кэша остановлена")
            break
        except Exception as e:
            logger.error(f"Ошибка периодической очистки: {e}")
