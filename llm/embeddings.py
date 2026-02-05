"""
Модуль для работы с эмбеддингами и PCA редукцией.

Workflow:
1. GigaChatClient создает embeddings 4096 dim
2. PCAReducer сжимает их до 2048 dim для Pinecone
3. EmbeddingManager управляет всем процессом
"""

import logging
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


class PCAReducer:
    """
    PCA редуктор для сжатия размерности эмбеддингов.

    Сжимает векторы с 4096 dimensions до 2048 для Pinecone.
    """

    def __init__(
        self,
        n_components: int = 2048,
        min_variance_ratio: float = 0.85,
    ):
        """
        Инициализация PCA редуктора.

        Args:
            n_components: Целевая размерность (2048 для Pinecone)
            min_variance_ratio: Минимальный порог объясненной дисперсии
        """
        self.n_components = n_components
        self.min_variance_ratio = min_variance_ratio
        self.pca: Optional[PCA] = None
        self.is_fitted = False

        logger.info(
            f"PCAReducer инициализирован: {n_components} компонент, "
            f"min variance ratio: {min_variance_ratio}"
        )

    def fit(self, embeddings: List[List[float]]) -> "PCAReducer":
        """
        Обучение PCA на корпусе эмбеддингов.

        Args:
            embeddings: Список векторов для обучения (N x 4096)

        Returns:
            self для chaining

        Raises:
            ValueError: Если недостаточно данных для обучения
        """
        embeddings_array = np.array(embeddings, dtype=np.float32)

        if len(embeddings_array) < self.n_components:
            raise ValueError(
                f"Недостаточно данных для PCA: {len(embeddings_array)} образцов, "
                f"требуется минимум {self.n_components}"
            )

        logger.info(
            f"Обучение PCA на {len(embeddings_array)} эмбеддингах "
            f"({embeddings_array.shape} → {self.n_components} dimensions)..."
        )

        self.pca = PCA(n_components=self.n_components, random_state=42)
        self.pca.fit(embeddings_array)
        self.is_fitted = True

        # Проверка качества редукции
        variance_ratio = self.pca.explained_variance_ratio_.sum()

        logger.info(f"✓ PCA обучена, variance ratio: {variance_ratio:.4f}")

        if variance_ratio < self.min_variance_ratio:
            logger.warning(
                f"⚠️ Variance ratio ({variance_ratio:.4f}) ниже порога "
                f"({self.min_variance_ratio}). Возможна потеря информации!"
            )

        return self

    def transform(self, embeddings: List[List[float]]) -> List[List[float]]:
        """
        Преобразование эмбеддингов через обученную PCA.

        Args:
            embeddings: Список векторов для преобразования (N x 4096)

        Returns:
            Сжатые векторы (N x 2048)

        Raises:
            RuntimeError: Если PCA не обучена
        """
        if not self.is_fitted:
            raise RuntimeError(
                "PCA не обучена! Вызовите fit() или load() перед transform()"
            )

        embeddings_array = np.array(embeddings, dtype=np.float32)

        logger.debug(
            f"Преобразование {len(embeddings_array)} эмбеддингов " f"через PCA..."
        )

        reduced = self.pca.transform(embeddings_array)

        logger.debug(
            f"✓ Размерность сжата: {embeddings_array.shape} → {reduced.shape}"
        )

        return reduced.tolist()

    def fit_transform(self, embeddings: List[List[float]]) -> List[List[float]]:
        """
        Обучение PCA и преобразование за один вызов.

        Args:
            embeddings: Список векторов (N x 4096)

        Returns:
            Сжатые векторы (N x 2048)
        """
        self.fit(embeddings)
        return self.transform(embeddings)

    def save(self, filepath: Path) -> None:
        """
        Сохранение обученной PCA модели.

        Args:
            filepath: Путь для сохранения (например, data/pca_model.pkl)

        Raises:
            RuntimeError: Если PCA не обучена
        """
        if not self.is_fitted:
            raise RuntimeError("PCA не обучена, нечего сохранять!")

        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "wb") as f:
            pickle.dump(self.pca, f)

        logger.info(f"✓ PCA модель сохранена: {filepath}")

    def load(self, filepath: Path) -> "PCAReducer":
        """
        Загрузка обученной PCA модели.

        Args:
            filepath: Путь к сохраненной модели

        Returns:
            self для chaining

        Raises:
            FileNotFoundError: Если файл не найден
        """
        if not filepath.exists():
            raise FileNotFoundError(f"PCA модель не найдена: {filepath}")

        with open(filepath, "rb") as f:
            self.pca = pickle.load(f)

        self.is_fitted = True

        variance_ratio = self.pca.explained_variance_ratio_.sum()
        logger.info(
            f"✓ PCA модель загружена из {filepath} "
            f"(variance ratio: {variance_ratio:.4f})"
        )

        return self

    def get_variance_ratio(self) -> float:
        """
        Получение суммарного variance ratio.

        Returns:
            Доля объясненной дисперсии (0.0 - 1.0)

        Raises:
            RuntimeError: Если PCA не обучена
        """
        if not self.is_fitted:
            raise RuntimeError("PCA не обучена!")

        return self.pca.explained_variance_ratio_.sum()


class EmbeddingManager:
    """
    Менеджер эмбеддингов с автоматической PCA редукцией.

    Управляет процессом:
    1. Создание эмбеддингов через GigaChatClient
    2. PCA редукция 4096 → 2048
    3. Кэширование PCA модели
    """

    def __init__(
        self,
        gigachat_client,
        pca_model_path: Optional[Path] = None,
        target_dim: int = 2048,
    ):
        """
        Инициализация менеджера эмбеддингов.

        Args:
            gigachat_client: Экземпляр GigaChatClient
            pca_model_path: Путь к PCA модели (для кэширования)
            target_dim: Целевая размерность
        """
        self.gigachat_client = gigachat_client
        self.pca_model_path = pca_model_path
        self.target_dim = target_dim

        self.pca_reducer = PCAReducer(n_components=target_dim)

        # Попытка загрузить сохраненную PCA модель
        if pca_model_path and pca_model_path.exists():
            try:
                self.pca_reducer.load(pca_model_path)
                logger.info("✓ PCA модель загружена из кэша")
            except Exception as e:
                logger.warning(f"⚠️ Не удалось загрузить PCA модель: {e}")

        logger.info(
            f"EmbeddingManager инициализирован " f"(target dimension: {target_dim})"
        )

    async def create_embeddings(
        self, texts: List[str], reduce_dim: bool = True
    ) -> List[List[float]]:
        """
        Создание эмбеддингов с опциональной PCA редукцией.

        Args:
            texts: Список текстов для векторизации
            reduce_dim: Применять ли PCA редукцию

        Returns:
            Список векторов (N x 4096 или N x 2048)
        """
        logger.debug(f"Создание эмбеддингов для {len(texts)} текстов...")

        # Получаем эмбеддинги от GigaChat (4096 dim)
        embeddings_4096 = await self.gigachat_client.get_embeddings(texts)

        # Применяем PCA редукцию если требуется
        if reduce_dim:
            if not self.pca_reducer.is_fitted:
                logger.warning(
                    "⚠️ PCA не обучена! Возвращаю оригинальные эмбеддинги 4096 dim. "
                    "Вызовите train_pca() сначала."
                )
                return embeddings_4096

            embeddings_2048 = self.pca_reducer.transform(embeddings_4096)
            return embeddings_2048

        return embeddings_4096

    async def train_pca(
        self, training_texts: List[str], save_model: bool = True
    ) -> float:
        """
        Обучение PCA на корпусе текстов.

        Args:
            training_texts: Тексты для обучения PCA
            save_model: Сохранить ли обученную модель

        Returns:
            Variance ratio обученной PCA

        Raises:
            ValueError: Если недостаточно текстов для обучения
        """
        if len(training_texts) < self.target_dim:
            raise ValueError(
                f"Недостаточно текстов для обучения PCA: {len(training_texts)}, "
                f"требуется минимум {self.target_dim}"
            )

        logger.info(
            f"Обучение PCA на {len(training_texts)} текстах. "
            f"Это может занять несколько минут..."
        )

        # Создаем эмбеддинги для всех текстов
        embeddings_4096 = await self.gigachat_client.get_embeddings(training_texts)

        # Обучаем PCA
        self.pca_reducer.fit(embeddings_4096)

        variance_ratio = self.pca_reducer.get_variance_ratio()

        # Сохраняем модель
        if save_model and self.pca_model_path:
            self.pca_reducer.save(self.pca_model_path)

        logger.info(f"✓ PCA обучена, variance ratio: {variance_ratio:.4f}")

        return variance_ratio

    async def create_embeddings_batch(
        self,
        texts: List[str],
        batch_size: int = 100,
        reduce_dim: bool = True,
    ) -> List[List[float]]:
        """
        Создание эмбеддингов батчами для больших корпусов.

        Args:
            texts: Список текстов
            batch_size: Размер батча
            reduce_dim: Применять ли PCA

        Returns:
            Список векторов
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            logger.info(
                f"Обработка батча {i//batch_size + 1}/"
                f"{(len(texts)-1)//batch_size + 1} "
                f"({len(batch)} текстов)..."
            )

            batch_embeddings = await self.create_embeddings(
                batch, reduce_dim=reduce_dim
            )
            all_embeddings.extend(batch_embeddings)

        logger.info(f"✓ Всего создано {len(all_embeddings)} эмбеддингов")

        return all_embeddings

    def get_embedding_dimension(self) -> int:
        """Получение текущей размерности эмбеддингов"""
        if self.pca_reducer.is_fitted:
            return self.target_dim
        return 4096


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


async def create_embedding_manager_from_config(gigachat_client) -> EmbeddingManager:
    """
    Создание EmbeddingManager из конфигурации.

    Args:
        gigachat_client: Экземпляр GigaChatClient

    Returns:
        Инициализированный EmbeddingManager
    """
    from config import PCA_MODEL_PATH, PCA_TARGET_DIM

    manager = EmbeddingManager(
        gigachat_client=gigachat_client,
        pca_model_path=PCA_MODEL_PATH,
        target_dim=PCA_TARGET_DIM,
    )

    return manager
