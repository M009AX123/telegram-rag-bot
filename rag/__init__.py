"""
RAG модуль для работы с векторным хранилищем, документами и pipeline.
"""

from .vector_store import (
    PineconeVectorStore,
    create_pinecone_store_from_config,
    ensure_index_exists,
)

from .document_loader import (
    DocumentLoader,
    create_document_loader_from_config,
    load_and_prepare_documents,
)

from .pipeline import (
    RAGPipeline,
    create_rag_pipeline,
)

__all__ = [
    "PineconeVectorStore",
    "create_pinecone_store_from_config",
    "ensure_index_exists",
    "DocumentLoader",
    "create_document_loader_from_config",
    "load_and_prepare_documents",
    "RAGPipeline",
    "create_rag_pipeline",
]
