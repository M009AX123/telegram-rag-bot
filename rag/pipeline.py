"""
RAG Pipeline - центральный компонент системы.

Объединяет все модули для обработки запросов пользователей.
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm import create_gigachat_client_from_config
from llm import create_embedding_manager_from_config
from rag import create_pinecone_store_from_config
from rag import create_document_loader_from_config
from cache import create_cache_manager_from_config
from memory import create_context_manager_from_config

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Основной RAG Pipeline для обработки запросов.

    Workflow:
    1. Проверка кэша
    2. Получение контекста диалога
    3. Embedding запроса + PCA
    4. Поиск в Pinecone
    5. Формирование промпта
    6. Генерация ответа (GigaChat)
    7. Сохранение в кэш
    """

    def __init__(self):
        """Инициализация RAG Pipeline"""
        self.gigachat_client = None
        self.embedding_manager = None
        self.vector_store = None
        self.document_loader = None
        self.cache_manager = None
        self.context_manager = None
        self.ragas_evaluator = None

        # Метрики
        self.total_queries = 0
        self.cache_hits = 0
        self.total_latency = 0.0

        logger.info("RAGPipeline создан")

    async def initialize(self):
        """Инициализация всех компонентов системы."""
        logger.info("=" * 70)
        logger.info("ИНИЦИАЛИЗАЦИЯ RAG PIPELINE")
        logger.info("=" * 70)

        # 1. GigaChat Client (синхронная функция)
        logger.info("\n[1/6] Инициализация GigaChat Client...")
        self.gigachat_client = create_gigachat_client_from_config()

        # 2. Embedding Manager
        logger.info("\n[2/6] Инициализация Embedding Manager...")
        self.embedding_manager = await create_embedding_manager_from_config(
            self.gigachat_client
        )

        # 3. Pinecone Vector Store
        logger.info("\n[3/6] Инициализация Pinecone Vector Store...")
        self.vector_store = await create_pinecone_store_from_config()

        # 4. Document Loader (синхронная функция)
        logger.info("\n[4/6] Инициализация Document Loader...")
        self.document_loader = create_document_loader_from_config()

        # 5. Cache Manager
        logger.info("\n[5/6] Инициализация Cache Manager...")
        self.cache_manager = await create_cache_manager_from_config()

        # 6. Context Manager (синхронная функция)
        logger.info("\n[6/7] Инициализация Context Manager...")
        self.context_manager = create_context_manager_from_config()

        # 7. RAGAS Evaluator
        logger.info("\n[7/7] Инициализация RAGAS Evaluator...")
        from evaluation.ragas_evaluator import create_ragas_evaluator_from_config

        self.ragas_evaluator = create_ragas_evaluator_from_config()

        logger.info("\n" + "=" * 70)
        logger.info("✅ RAG PIPELINE ГОТОВ К РАБОТЕ")
        logger.info("=" * 70)

    async def ingest_documents(self, force_reload: bool = False):
        """
        Загрузка документов в систему (одноразовая операция).

        Args:
            force_reload: Принудительная перезагрузка документов
        """
        from config import KNOWLEDGE_BASE_DIR

        logger.info("\n" + "=" * 70)
        logger.info("ЗАГРУЗКА ДОКУМЕНТОВ В СИСТЕМУ")
        logger.info("=" * 70)

        # Проверка: уже загружены?
        stats = await self.vector_store.get_stats()

        if stats.get("total_vectors", 0) > 0 and not force_reload:
            logger.info(
                f"✓ Документы уже загружены: {stats['total_vectors']} векторов"
            )
            return

        if force_reload:
            logger.warning("⚠️ Принудительная перезагрузка документов...")
            await self.vector_store.delete_vectors(delete_all=True)

        # 1. Загрузка и chunking
        logger.info("\n[1/4] Загрузка RTF файлов...")
        chunks, metadata = self.document_loader.load_knowledge_base(
            KNOWLEDGE_BASE_DIR, show_progress=True
        )

        if not chunks:
            logger.error("❌ Не найдено документов для загрузки!")
            return

        logger.info(f"✓ Загружено {len(chunks)} чанков из документов")

        # 2. Обучение PCA (если не обучена)
        logger.info("\n[2/4] Проверка PCA модели...")

        if not self.embedding_manager.pca_reducer.is_fitted:
            logger.info("Обучение PCA на корпусе документов...")
            logger.info("⏳ Это займет несколько минут, подождите...")

            variance_ratio = await self.embedding_manager.train_pca(
                training_texts=chunks, save_model=True
            )

            logger.info(f"✓ PCA обучена, variance ratio: {variance_ratio:.4f}")
        else:
            logger.info("✓ PCA модель уже загружена")

        # 3. Создание embeddings
        logger.info("\n[3/4] Создание эмбеддингов (с PCA редукцией)...")
        logger.info("⏳ Это займет несколько минут...")

        embeddings = await self.embedding_manager.create_embeddings_batch(
            texts=chunks, batch_size=50, reduce_dim=True
        )

        logger.info(
            f"✓ Создано {len(embeddings)} эмбеддингов "
            f"({len(embeddings[0])} dimensions)"
        )

        # 4. Upsert в Pinecone
        logger.info("\n[4/4] Загрузка в Pinecone...")

        result = await self.vector_store.upsert_documents(
            embeddings=embeddings,
            texts=chunks,
            metadatas=metadata,
            batch_size=100,
            show_progress=True,
        )

        logger.info(
            f"✓ Загружено в Pinecone: {result['upserted']} векторов, "
            f"ошибок: {result['failed']}"
        )

        logger.info("\n" + "=" * 70)
        logger.info("✅ ДОКУМЕНТЫ УСПЕШНО ЗАГРУЖЕНЫ")
        logger.info("=" * 70)

    async def query(
        self,
        user_id: int,
        query_text: str,
        use_cache: bool = True,
        use_context: bool = True,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Основной метод обработки запроса пользователя.

        Args:
            user_id: ID пользователя Telegram
            query_text: Текст запроса
            use_cache: Использовать кэш
            use_context: Использовать контекст диалога
            top_k: Количество релевантных документов

        Returns:
            Словарь с результатом:
            {
                "answer": str,
                "context_docs": List[Dict],
                "from_cache": bool,
                "latency_ms": int,
                "sources": List[str]
            }
        """
        start_time = time.time()
        self.total_queries += 1

        logger.info(f"\n{'='*70}")
        logger.info(f"ОБРАБОТКА ЗАПРОСА (user: {user_id})")
        logger.info(f"Query: {query_text[:100]}...")
        logger.info(f"{'='*70}")

        # 1. Проверка кэша
        if use_cache:
            logger.info("\n[1] Проверка кэша...")
            cached = await self.cache_manager.get(query_text)

            if cached:
                self.cache_hits += 1
                latency_ms = int((time.time() - start_time) * 1000)

                logger.info(f"✓ CACHE HIT! (latency: {latency_ms}ms)")

                return {
                    "answer": cached["answer"],
                    "context_docs": cached.get("context_docs", []),
                    "from_cache": True,
                    "latency_ms": latency_ms,
                    "sources": self._extract_sources(cached.get("context_docs", [])),
                }

            logger.info("Cache miss, продолжаем обработку...")

        # 2. Получение контекста диалога
        conversation_context = []
        if use_context:
            logger.info("\n[2] Получение контекста диалога...")
            conversation_context = await self.context_manager.get_context(
                user_id, max_messages=6
            )
            logger.info(f"✓ Контекст: {len(conversation_context)} сообщений")

        # 3. Создание embedding запроса
        logger.info("\n[3] Создание эмбеддинга запроса...")
        query_embeddings = await self.embedding_manager.create_embeddings(
            texts=[query_text], reduce_dim=True
        )
        query_embedding = query_embeddings[0] if query_embeddings else []
        logger.info(f"✓ Эмбеддинг создан: {len(query_embedding)} dim")

        # 4. Поиск в Pinecone
        logger.info(f"\n[4] Поиск релевантных документов (top_k={top_k})...")
        search_results = await self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            include_metadata=True,
        )

        logger.info(f"✓ Найдено {len(search_results)} документов:")
        for i, doc in enumerate(search_results, 1):
            meta = doc.get("metadata", {})
            logger.info(
                f"  {i}. Score: {doc.get('score', 0):.4f}, "
                f"Source: {meta.get('source', 'unknown')}"
            )

        # 5. Формирование промпта с контекстом
        logger.info("\n[5] Формирование промпта...")
        prompt = self._build_prompt(
            query=query_text,
            relevant_docs=search_results,
            conversation_context=conversation_context,
        )

        # 6. Генерация ответа через GigaChat
        logger.info("\n[6] Генерация ответа через GigaChat...")

        messages = []

        try:
            from llm.prompts import SYSTEM_PROMPT
        except ImportError:
            SYSTEM_PROMPT = "Ты экспертный ассистент. Отвечай на русском, кратко и по делу."

        messages.append({"role": "system", "content": SYSTEM_PROMPT})

        if conversation_context:
            for msg in conversation_context[-4:]:
                if msg["role"] in ["user", "assistant"]:
                    messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": prompt})

        answer = await self.gigachat_client.chat_completion(
            messages=messages, temperature=0.7, max_tokens=1024
        )

        logger.info(f"✓ Ответ получен ({len(answer)} символов)")

        # 7. Сохранение в кэш
        if use_cache:
            logger.info("\n[7] Сохранение в кэш...")
            await self.cache_manager.set(
                query=query_text,
                answer=answer,
                context_docs=search_results,
                rag_score=None,
            )

        # 8. Асинхронная оценка RAGAS (не блокирует ответ)
        if self.ragas_evaluator:
            context_texts = [doc.get("text", "") for doc in search_results]
            await self.ragas_evaluator.evaluate_async(
                query=query_text,
                answer=answer,
                contexts=context_texts,
                ground_truth=None,
            )

        latency_ms = int((time.time() - start_time) * 1000)
        self.total_latency += latency_ms

        logger.info(f"\n{'='*70}")
        logger.info(f"✅ ЗАПРОС ОБРАБОТАН (latency: {latency_ms}ms)")
        logger.info(f"{'='*70}")

        return {
            "answer": answer,
            "context_docs": search_results,
            "from_cache": False,
            "latency_ms": latency_ms,
            "sources": self._extract_sources(search_results),
        }

    def _build_prompt(
        self,
        query: str,
        relevant_docs: List[Dict],
        conversation_context: List[Dict],
    ) -> str:
        """
        Построение промпта с релевантным контекстом.
        """
        context_parts = []
        for i, doc in enumerate(relevant_docs, 1):
            text = doc.get("text", "")
            meta = doc.get("metadata", {})
            source = meta.get("source", "unknown")
            context_parts.append(f"[Документ {i} - {source}]\n{text}")

        context_str = "\n\n".join(context_parts)

        prompt = f"""Используя следующий контекст из базы знаний, ответь на вопрос пользователя.

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:
{context_str}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{query}

ИНСТРУКЦИИ:
- Используй ТОЛЬКО информацию из предоставленного контекста
- Если в контексте нет информации для ответа, честно скажи об этом
- Давай конкретные и практичные ответы
- Приводи примеры когда это уместно
- Отвечай на русском языке

ОТВЕТ:"""

        return prompt

    def _extract_sources(self, docs: List[Dict]) -> List[str]:
        """Извлечение источников из документов."""
        sources = set()
        for doc in docs:
            if "metadata" in doc and "source" in doc["metadata"]:
                sources.add(doc["metadata"]["source"])
        return sorted(list(sources))

    async def get_stats(self) -> Dict[str, Any]:
        """
        Получение статистики RAG Pipeline.
        """
        vector_stats = await self.vector_store.get_stats()
        cache_stats = await self.cache_manager.get_stats()
        context_stats = await self.context_manager.get_stats()

        avg_latency = (
            self.total_latency / self.total_queries if self.total_queries > 0 else 0
        )

        cache_hit_rate = (
            (self.cache_hits / self.total_queries * 100) if self.total_queries > 0 else 0
        )

        result = {
            "pipeline": {
                "total_queries": self.total_queries,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(cache_hit_rate, 2),
                "avg_latency_ms": round(avg_latency, 2),
            },
            "vector_store": vector_stats,
            "cache": cache_stats,
            "context": context_stats,
            "embedding_dim": self.embedding_manager.get_embedding_dimension(),
        }

        # В конце метода get_stats
        if self.ragas_evaluator:
            ragas_stats = await self.ragas_evaluator.get_aggregated_stats(last_n=100)
            result["ragas"] = ragas_stats

        return result


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


async def create_rag_pipeline() -> RAGPipeline:
    """
    Создание и инициализация RAG Pipeline.

    Returns:
        Готовый к работе RAGPipeline
    """
    pipeline = RAGPipeline()
    await pipeline.initialize()
    return pipeline
