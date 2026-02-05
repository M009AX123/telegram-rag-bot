"""
LLM модуль для работы с GigaChat API и эмбеддингами.
"""

from .gigachat_client import (
    GigaChatClient,
    GigaChatError,
    GigaChatAuthError,
    GigaChatRateLimitError,
    create_gigachat_client_from_config,
)

from .embeddings import (
    PCAReducer,
    EmbeddingManager,
    create_embedding_manager_from_config,
)

__all__ = [
    "GigaChatClient",
    "GigaChatError",
    "GigaChatAuthError",
    "GigaChatRateLimitError",
    "create_gigachat_client_from_config",
    "PCAReducer",
    "EmbeddingManager",
    "create_embedding_manager_from_config",
]
