"""
RAGAS Evaluator для оценки качества RAG системы.

Оценивает faithfulness, relevancy, precision и recall.
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class RAGASEvaluator:
    """
    Оценщик качества RAG на основе RAGAS метрик.

    Атрибуты:
        log_path: Путь к файлу логов метрик
        enabled: Включена ли оценка
        use_ragas: Использовать ли библиотеку RAGAS
    """

    def __init__(self, log_path: Optional[Path] = None, enabled: bool = True):
        """
        Инициализация RAGAS оценщика.

        Args:
            log_path: Путь к файлу логов (JSONL)
            enabled: Включить оценку
        """
        self.log_path = log_path
        self.enabled = enabled
        self.use_ragas = False

        # Попытка импорта RAGAS
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset

            self.ragas_evaluate = evaluate
            self.metrics = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
            }
            self.Dataset = Dataset
            self.use_ragas = True

            logger.info("✓ RAGAS библиотека загружена")

        except ImportError as e:
            logger.warning(
                f"⚠️ RAGAS недоступен: {e}. " "Используется упрощенная оценка."
            )
            self.use_ragas = False

        # Создание директории для логов
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"RAGASEvaluator инициализирован "
            f"(enabled={enabled}, use_ragas={self.use_ragas})"
        )

    async def evaluate(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Оценка RAG ответа.

        Args:
            query: Запрос пользователя
            answer: Ответ системы
            contexts: Список контекстных документов
            ground_truth: Эталонный ответ (опционально)

        Returns:
            Словарь с метриками:
            {
                "faithfulness": 0.92,
                "answer_relevancy": 0.88,
                "context_precision": 0.85,
                "context_recall": 0.90,
                "overall_score": 0.89
            }
        """
        if not self.enabled:
            return {}

        logger.debug(f"Оценка RAG для запроса: {query[:50]}...")

        try:
            if self.use_ragas and ground_truth:
                # Полная оценка через RAGAS
                scores = await self._evaluate_with_ragas(
                    query, answer, contexts, ground_truth
                )
            else:
                # Упрощенная оценка без RAGAS
                scores = await self._evaluate_simple(query, answer, contexts)

            # Вычисление общего score
            if scores:
                overall = sum(scores.values()) / len(scores)
                scores["overall_score"] = round(overall, 4)

            # Логирование результатов
            if self.log_path:
                await self._log_metrics(query, answer, contexts, scores)

            logger.debug(
                f"✓ Оценка завершена: overall={scores.get('overall_score', 0):.4f}"
            )

            return scores

        except Exception as e:
            logger.error(f"Ошибка оценки RAGAS: {e}")
            return {}

    async def _evaluate_with_ragas(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: str,
    ) -> Dict[str, float]:
        """
        Полная оценка через RAGAS библиотеку.

        ВАЖНО: Требует дополнительные LLM вызовы!
        """
        try:
            # Подготовка данных для RAGAS
            data = {
                "question": [query],
                "answer": [answer],
                "contexts": [contexts],
                "ground_truth": [ground_truth],
            }

            dataset = self.Dataset.from_dict(data)

            # Запуск оценки в отдельном потоке (блокирующая операция)
            result = await asyncio.to_thread(
                self.ragas_evaluate, dataset, metrics=list(self.metrics.values())
            )

            # Извлечение scores
            scores = {}
            for metric_name in self.metrics.keys():
                if metric_name in result:
                    scores[metric_name] = round(float(result[metric_name]), 4)

            return scores

        except Exception as e:
            logger.error(f"Ошибка RAGAS evaluation: {e}")
            return await self._evaluate_simple(query, answer, contexts)

    async def _evaluate_simple(
        self, query: str, answer: str, contexts: List[str]
    ) -> Dict[str, float]:
        """
        Упрощенная оценка без RAGAS (эвристики).

        Использует простые метрики на основе:
        - Длины ответа
        - Пересечения слов с запросом
        - Пересечения с контекстом
        """
        scores = {}

        # 1. Answer Relevancy (простая эвристика)
        query_words = set(query.lower().split())
        answer_words = set(answer.lower().split())

        if query_words:
            overlap = len(query_words & answer_words)
            scores["answer_relevancy"] = round(
                min(overlap / len(query_words), 1.0), 4
            )
        else:
            scores["answer_relevancy"] = 0.0

        # 2. Faithfulness (пересечение с контекстом)
        if contexts:
            context_text = " ".join(contexts).lower()
            context_words = set(context_text.split())

            if context_words:
                overlap = len(answer_words & context_words)
                scores["faithfulness"] = round(
                    min(overlap / len(answer_words), 1.0) if answer_words else 0.0, 4
                )
            else:
                scores["faithfulness"] = 0.0
        else:
            scores["faithfulness"] = 0.0

        # 3. Context Precision (эвристика: если контекст не пустой = хорошо)
        if contexts and any(ctx.strip() for ctx in contexts):
            scores["context_precision"] = 0.85
        else:
            scores["context_precision"] = 0.0

        # 4. Context Recall (предполагаем что контекст достаточен)
        if contexts:
            scores["context_recall"] = 0.80
        else:
            scores["context_recall"] = 0.0

        return scores

    async def _log_metrics(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        scores: Dict[str, float],
    ):
        """Логирование метрик в JSONL файл."""
        try:
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "query": query[:200],  # Ограничиваем размер
                "answer": answer[:500],
                "contexts_count": len(contexts),
                "scores": scores,
            }

            # Append в JSONL файл
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

            logger.debug(f"✓ Метрики записаны в {self.log_path}")

        except Exception as e:
            logger.error(f"Ошибка записи метрик: {e}")

    async def evaluate_async(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
    ):
        """
        Асинхронная оценка в фоновом режиме.

        Не блокирует основной поток, подходит для production.
        """
        if not self.enabled:
            return

        # Запускаем оценку в фоновой задаче
        asyncio.create_task(self.evaluate(query, answer, contexts, ground_truth))

        logger.debug("Фоновая оценка RAGAS запущена")

    async def get_aggregated_stats(
        self, last_n: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Получение агрегированной статистики из логов.

        Args:
            last_n: Последние N записей (если None - все)

        Returns:
            Словарь со статистикой:
            - total_evaluations: количество оценок
            - avg_scores: средние значения метрик
            - min_scores: минимальные значения
            - max_scores: максимальные значения
        """
        if not self.log_path or not self.log_path.exists():
            return {"total_evaluations": 0, "error": "Log file not found"}

        try:
            # Чтение JSONL файла
            entries = []
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))

            # Ограничение по last_n
            if last_n:
                entries = entries[-last_n:]

            if not entries:
                return {"total_evaluations": 0}

            # Агрегация метрик
            metric_names = [
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
                "overall_score",
            ]

            aggregated = {
                "total_evaluations": len(entries),
                "avg_scores": {},
                "min_scores": {},
                "max_scores": {},
            }

            for metric in metric_names:
                values = [
                    entry["scores"].get(metric, 0)
                    for entry in entries
                    if "scores" in entry and metric in entry["scores"]
                ]

                if values:
                    aggregated["avg_scores"][metric] = round(
                        sum(values) / len(values), 4
                    )
                    aggregated["min_scores"][metric] = round(min(values), 4)
                    aggregated["max_scores"][metric] = round(max(values), 4)

            return aggregated

        except Exception as e:
            logger.error(f"Ошибка чтения статистики: {e}")
            return {"error": str(e)}


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


def create_ragas_evaluator_from_config() -> RAGASEvaluator:
    """
    Создание RAGASEvaluator из конфигурации.

    Returns:
        Инициализированный RAGASEvaluator
    """
    from config import RAGAS_LOG_PATH, RAGAS_ENABLED

    evaluator = RAGASEvaluator(log_path=RAGAS_LOG_PATH, enabled=RAGAS_ENABLED)

    return evaluator
