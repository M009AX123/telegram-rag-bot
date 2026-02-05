"""
Минимальный тест загрузки
"""
import asyncio
import logging
from pathlib import Path

logging.basicConfig(level=logging.DEBUG)


async def minimal_test():
    print("\n=== МИНИМАЛЬНЫЙ ТЕСТ ===\n")

    # 1. GigaChat (синхронная фабрика)
    print("[1] GigaChat...")
    from llm.gigachat_client import create_gigachat_client_from_config

    client = create_gigachat_client_from_config()
    print("✓ GigaChat OK")

    # 2. Embeddings
    print("\n[2] Embeddings...")
    from llm.embeddings import create_embedding_manager_from_config

    emb_mgr = await create_embedding_manager_from_config(client)
    print("✓ Embeddings OK")

    # 3. Pinecone
    print("\n[3] Pinecone...")
    from rag.vector_store import create_pinecone_store_from_config

    store = await create_pinecone_store_from_config()
    print("✓ Pinecone OK")

    # 4. Document Loader
    print("\n[4] Document Loader...")
    from rag.document_loader import create_document_loader_from_config
    from config import KNOWLEDGE_BASE_DIR

    loader = create_document_loader_from_config()
    rtf_files = list(KNOWLEDGE_BASE_DIR.glob("*.rtf"))
    print(f"✓ Найдено RTF файлов: {len(rtf_files)}")

    if len(rtf_files) == 0:
        print("❌ НЕТ RTF ФАЙЛОВ!")
        return

    print("\n=== ВСЕ КОМПОНЕНТЫ РАБОТАЮТ ===")


if __name__ == "__main__":
    asyncio.run(minimal_test())
