"""
Evaluation модуль для оценки качества RAG.
"""

from .ragas_evaluator import (
    RAGASEvaluator,
    create_ragas_evaluator_from_config,
)

__all__ = [
    "RAGASEvaluator",
    "create_ragas_evaluator_from_config",
]
