"""
Document Loader для загрузки и обработки RTF документов.

Поддерживает умное разбиение на чанки с сохранением контекста.
"""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from striprtf.striprtf import rtf_to_text
from tqdm import tqdm

logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Загрузчик документов с поддержкой RTF и умным chunking.

    Атрибуты:
        chunk_size: Целевой размер чанка в символах
        chunk_overlap: Размер перекрытия между чанками
        min_chunk_size: Минимальный размер валидного чанка
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50,
    ):
        """
        Инициализация загрузчика документов.

        Args:
            chunk_size: Целевой размер чанка (символов)
            chunk_overlap: Перекрытие между чанками (символов)
            min_chunk_size: Минимальный размер чанка (символов)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        logger.info(
            f"DocumentLoader инициализирован: "
            f"chunk_size={chunk_size}, overlap={chunk_overlap}"
        )

    def load_rtf_file(self, file_path: Path) -> str:
        """
        Загрузка и парсинг RTF файла.

        Args:
            file_path: Путь к RTF файлу

        Returns:
            Plain text содержимое

        Raises:
            FileNotFoundError: Если файл не найден
            ValueError: Если файл не RTF формата
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Файл не найден: {file_path}")

        if file_path.suffix.lower() not in [".rtf", ".rtfd"]:
            raise ValueError(f"Неподдерживаемый формат: {file_path.suffix}")

        logger.debug(f"Загрузка RTF файла: {file_path.name}")

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                rtf_content = f.read()

            # Конвертация RTF в plain text
            text = rtf_to_text(rtf_content)

            # Очистка текста
            text = self._clean_text(text)

            logger.debug(
                f"✓ Файл загружен: {len(text)} символов, "
                f"{file_path.stat().st_size} bytes"
            )

            return text

        except Exception as e:
            logger.error(f"Ошибка чтения файла {file_path}: {e}")
            raise

    def _clean_text(self, text: str) -> str:
        """
        Очистка текста от лишних символов и форматирования.

        Args:
            text: Исходный текст

        Returns:
            Очищенный текст
        """
        # Удаление множественных пробелов
        text = re.sub(r"\s+", " ", text)

        # Удаление множественных переносов строк (оставляем max 2)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Удаление пробелов в начале/конце строк
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        # Общая очистка
        text = text.strip()

        return text

    def chunk_text(self, text: str, preserve_paragraphs: bool = True) -> List[str]:
        """
        Умное разбиение текста на чанки.

        Стратегия:
        1. Разбиваем по параграфам (\\n\\n)
        2. Если параграф больше chunk_size - разбиваем по предложениям
        3. Если предложение больше chunk_size - разбиваем по символам
        4. Добавляем overlap между чанками

        Args:
            text: Текст для разбиения
            preserve_paragraphs: Пытаться сохранять параграфы целыми

        Returns:
            Список чанков
        """
        if not text or len(text) < self.min_chunk_size:
            logger.warning(f"Текст слишком короткий: {len(text)} символов")
            return [text] if text else []

        logger.debug(f"Chunking текста: {len(text)} символов...")

        chunks = []

        if preserve_paragraphs:
            # Разбиваем по параграфам
            paragraphs = text.split("\n\n")
            current_chunk = ""

            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if not paragraph:
                    continue

                # Если параграф помещается в текущий чанк
                if len(current_chunk) + len(paragraph) + 2 <= self.chunk_size:
                    if current_chunk:
                        current_chunk += "\n\n" + paragraph
                    else:
                        current_chunk = paragraph

                # Если текущий чанк не пустой и добавление превысит размер
                elif current_chunk:
                    chunks.append(current_chunk)
                    # Добавляем overlap
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_chunk = (
                        overlap_text + "\n\n" + paragraph if overlap_text else paragraph
                    )

                # Если параграф слишком большой - разбиваем его
                else:
                    if len(paragraph) > self.chunk_size:
                        para_chunks = self._split_large_text(paragraph)
                        if para_chunks:
                            chunks.extend(para_chunks[:-1])
                            current_chunk = para_chunks[-1]
                    else:
                        current_chunk = paragraph

            # Добавляем последний чанк
            if current_chunk:
                chunks.append(current_chunk)

        else:
            # Простое разбиение с overlap
            chunks = self._simple_chunk(text)

        # Фильтрация слишком коротких чанков
        chunks = [
            chunk.strip() for chunk in chunks if len(chunk.strip()) >= self.min_chunk_size
        ]

        logger.debug(f"✓ Создано {len(chunks)} чанков")

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """
        Получение overlap текста из конца предыдущего чанка.

        Пытается взять целые предложения.

        Args:
            text: Текст для извлечения overlap

        Returns:
            Overlap текст
        """
        if len(text) <= self.chunk_overlap:
            return text

        # Берём последние chunk_overlap символов
        overlap_candidate = text[-self.chunk_overlap :]

        # Ищем начало предложения
        sentence_starts = [". ", "! ", "? ", "\n"]
        best_start = 0

        for delimiter in sentence_starts:
            pos = overlap_candidate.find(delimiter)
            if pos != -1 and pos > best_start:
                best_start = pos + len(delimiter)

        if best_start > 0:
            return overlap_candidate[best_start:].strip()

        return overlap_candidate.strip()

    def _split_large_text(self, text: str) -> List[str]:
        """
        Разбиение большого текста по предложениям.

        Args:
            text: Текст для разбиения

        Returns:
            Список чанков
        """
        # Разбиваем на предложения
        sentences = re.split(r"([.!?]+\s+)", text)

        # Собираем предложения с их разделителями
        full_sentences = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                full_sentences.append(sentences[i] + sentences[i + 1])
            else:
                full_sentences.append(sentences[i])

        # Если осталось что-то в конце
        if len(sentences) % 2 == 1:
            full_sentences.append(sentences[-1])

        chunks = []
        current_chunk = ""

        for sentence in full_sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Если предложение помещается
            if len(current_chunk) + len(sentence) + 1 <= self.chunk_size:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

            else:
                # Сохраняем текущий чанк
                if current_chunk:
                    chunks.append(current_chunk)
                    overlap_text = self._get_overlap_text(current_chunk)
                    current_chunk = (
                        overlap_text + " " + sentence if overlap_text else sentence
                    )
                else:
                    # Одно предложение больше chunk_size - всё равно добавляем
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _simple_chunk(self, text: str) -> List[str]:
        """
        Простое разбиение с фиксированным размером и overlap.

        Args:
            text: Текст для разбиения

        Returns:
            Список чанков
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunks.append(chunk.strip())

            start = end - self.chunk_overlap

        return chunks

    def load_knowledge_base(
        self, directory: Path, show_progress: bool = True
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Загрузка всей базы знаний из директории.

        Args:
            directory: Путь к директории с RTF файлами
            show_progress: Показывать progress bar

        Returns:
            Кортеж (список чанков, список метаданных)

        Raises:
            FileNotFoundError: Если директория не найдена
        """
        if not directory.exists():
            raise FileNotFoundError(f"Директория не найдена: {directory}")

        logger.info(f"Загрузка базы знаний из: {directory}")

        # Поиск всех RTF файлов
        rtf_files = list(directory.glob("*.rtf")) + list(directory.glob("*.rtfd"))

        if not rtf_files:
            logger.warning(f"RTF файлы не найдены в {directory}")
            return [], []

        logger.info(f"Найдено {len(rtf_files)} RTF файлов")

        all_chunks = []
        all_metadata = []

        iterator = (
            tqdm(rtf_files, desc="Загрузка файлов") if show_progress else rtf_files
        )

        for file_path in iterator:
            try:
                # Загружаем файл
                text = self.load_rtf_file(file_path)

                # Разбиваем на чанки
                chunks = self.chunk_text(text)

                # Создаем метаданные для каждого чанка
                for chunk_id, chunk in enumerate(chunks):
                    metadata = {
                        "source": file_path.name,
                        "chunk_id": chunk_id,
                        "total_chunks": len(chunks),
                        "file_size": file_path.stat().st_size,
                        "doc_type": "rtf",
                        "processed_at": datetime.now().isoformat(),
                    }

                    all_chunks.append(chunk)
                    all_metadata.append(metadata)

                logger.debug(f"✓ {file_path.name}: {len(chunks)} чанков")

            except Exception as e:
                logger.error(f"Ошибка обработки {file_path.name}: {e}")
                continue

        logger.info(
            f"✓ Загрузка завершена: {len(all_chunks)} чанков из "
            f"{len(rtf_files)} файлов"
        )

        return all_chunks, all_metadata

    def get_stats(self, texts: List[str]) -> Dict[str, Any]:
        """
        Получение статистики по чанкам.

        Args:
            texts: Список чанков

        Returns:
            Словарь со статистикой
        """
        if not texts:
            return {
                "total_chunks": 0,
                "avg_chunk_size": 0,
                "min_chunk_size": 0,
                "max_chunk_size": 0,
                "total_chars": 0,
            }

        chunk_sizes = [len(text) for text in texts]

        return {
            "total_chunks": len(texts),
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "total_chars": sum(chunk_sizes),
        }


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


def create_document_loader_from_config() -> DocumentLoader:
    """
    Создание DocumentLoader из конфигурации.

    Returns:
        Инициализированный DocumentLoader
    """
    from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE

    loader = DocumentLoader(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        min_chunk_size=MIN_CHUNK_SIZE,
    )

    return loader


def load_and_prepare_documents(
    directory: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Загрузка и подготовка документов для RAG системы.

    Args:
        directory: Путь к директории с документами
        chunk_size: Размер чанка
        chunk_overlap: Overlap между чанками

    Returns:
        Кортеж (чанки, метаданные)
    """
    loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks, metadata = loader.load_knowledge_base(directory, show_progress=True)

    # Вывод статистики
    stats = loader.get_stats(chunks)
    logger.info(f"\n📊 Статистика загрузки:")
    logger.info(f"  Всего чанков: {stats['total_chunks']}")
    logger.info(f"  Средний размер: {stats['avg_chunk_size']:.0f} символов")
    logger.info(f"  Min/Max: {stats['min_chunk_size']}/{stats['max_chunk_size']}")
    logger.info(f"  Всего символов: {stats['total_chars']}")

    return chunks, metadata
