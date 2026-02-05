"""
Тест Document Loader
"""
import logging
from pathlib import Path
from rag import create_document_loader_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def test_document_loader():
    print("=" * 70)
    print("ТЕСТ DOCUMENT LOADER")
    print("=" * 70)

    # Инициализация
    print("\n[1] Инициализация loader...")
    loader = create_document_loader_from_config()
    print(
        f"✓ Loader создан: chunk_size={loader.chunk_size}, overlap={loader.chunk_overlap}"
    )

    # Проверка наличия документов
    from config import KNOWLEDGE_BASE_DIR

    rtf_files = list(KNOWLEDGE_BASE_DIR.glob("*.rtf"))
    print(f"\n[2] Проверка базы знаний...")
    print(f"  Директория: {KNOWLEDGE_BASE_DIR}")
    print(f"  RTF файлов найдено: {len(rtf_files)}")

    if not rtf_files:
        print("\n⚠️ RTF файлы не найдены!")
        print(f"   Добавьте RTF файлы в: {KNOWLEDGE_BASE_DIR}")
        return

    # Загрузка документов
    print("\n[3] Загрузка и chunking документов...")
    chunks, metadata = loader.load_knowledge_base(KNOWLEDGE_BASE_DIR, show_progress=True)

    print(f"\n✓ Загружено:")
    print(f"  Файлов: {len(rtf_files)}")
    print(f"  Чанков: {len(chunks)}")
    print(f"  Метаданных: {len(metadata)}")

    # Статистика
    print("\n[4] Статистика чанков...")
    stats = loader.get_stats(chunks)
    print(f"  Всего чанков: {stats['total_chunks']}")
    print(f"  Средний размер: {stats['avg_chunk_size']:.0f} символов")
    print(f"  Min размер: {stats['min_chunk_size']} символов")
    print(f"  Max размер: {stats['max_chunk_size']} символов")
    print(f"  Всего символов: {stats['total_chars']:,}")

    # Примеры чанков
    print("\n[5] Примеры чанков:")
    for i in range(min(3, len(chunks))):
        print(f"\n  Чанк {i+1}:")
        print(f"    Источник: {metadata[i]['source']}")
        print(f"    Размер: {len(chunks[i])} символов")
        print(f"    Превью: {chunks[i][:100]}...")

    print("\n" + "=" * 70)
    print("✅ ТЕСТ ЗАВЕРШЕН")
    print("=" * 70)


if __name__ == "__main__":
    test_document_loader()
