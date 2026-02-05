"""
Тест RAGAS Evaluator
"""
import asyncio
import logging
from evaluation import create_ragas_evaluator_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_ragas_evaluator():
    print("=" * 70)
    print("ТЕСТ RAGAS EVALUATOR")
    print("=" * 70)

    # Инициализация
    print("\n[1] Инициализация evaluator...")
    evaluator = create_ragas_evaluator_from_config()
    print(f"✓ Evaluator создан (use_ragas={evaluator.use_ragas})")

    # Тестовые данные
    test_query = "Что такое Chain-of-Thought промптинг?"
    test_answer = """Chain-of-Thought (CoT) — это техника промптинга, которая побуждает 
    языковую модель рассуждать пошагово. Вместо того чтобы сразу давать финальный ответ,
    модель разбивает задачу на промежуточные шаги рассуждений."""

    test_contexts = [
        "Chain-of-Thought промптинг помогает модели рассуждать последовательно.",
        "CoT техника улучшает качество ответов на сложные вопросы.",
        "Метод впервые предложен в работе Wei et al. 2022.",
    ]

    test_ground_truth = "Chain-of-Thought — техника пошагового рассуждения для LLM"

    # Тест базовой оценки
    print("\n[2] Тест оценки (упрощенный метод)...")
    scores = await evaluator.evaluate(
        query=test_query,
        answer=test_answer,
        contexts=test_contexts,
        ground_truth=test_ground_truth,
    )

    if scores:
        print("✓ Оценка завершена:")
        for metric, value in scores.items():
            print(f"  {metric}: {value:.4f}")
    else:
        print("⚠️ Оценка отключена или недоступна")

    # Тест асинхронной оценки
    print("\n[3] Тест асинхронной оценки (фоновая)...")
    await evaluator.evaluate_async(
        query="Что такое Few-Shot Learning?",
        answer="Few-Shot Learning — метод обучения с небольшим количеством примеров.",
        contexts=["Few-shot предполагает использование 2-5 примеров в промпте."],
    )
    print("✓ Фоновая оценка запущена")

    # Даем время на выполнение фоновой задачи
    await asyncio.sleep(1)

    # Тест множественных оценок
    print("\n[4] Тест множественных оценок...")
    test_cases = [
        (
            "Что такое Zero-Shot?",
            "Zero-Shot — промптинг без примеров",
            ["Zero-shot без примеров"],
        ),
        (
            "Что такое ReAct?",
            "ReAct сочетает рассуждение и действия",
            ["ReAct = Reasoning + Acting"],
        ),
        ("Что такое ToT?", "Tree of Thoughts использует древовидный поиск", ["ToT расширяет CoT"]),
    ]

    for query, answer, contexts in test_cases:
        await evaluator.evaluate_async(query, answer, contexts)

    print(f"✓ Запущено {len(test_cases)} фоновых оценок")

    # Даем время на завершение
    await asyncio.sleep(2)

    # Статистика
    print("\n[5] Агрегированная статистика...")
    stats = await evaluator.get_aggregated_stats()

    if "total_evaluations" in stats and stats["total_evaluations"] > 0:
        print(f"✓ Всего оценок: {stats['total_evaluations']}")

        if "avg_scores" in stats:
            print("\n  Средние значения:")
            for metric, value in stats["avg_scores"].items():
                print(f"    {metric}: {value:.4f}")

        if "min_scores" in stats and "max_scores" in stats:
            print("\n  Диапазон:")
            for metric in stats["min_scores"]:
                min_val = stats["min_scores"][metric]
                max_val = stats["max_scores"][metric]
                print(f"    {metric}: {min_val:.4f} - {max_val:.4f}")
    else:
        print("⚠️ Статистика пока недоступна")

    # Проверка лог файла
    print("\n[6] Проверка лог файла...")
    if evaluator.log_path and evaluator.log_path.exists():
        with open(evaluator.log_path, "r") as f:
            lines = f.readlines()
        print(f"✓ Лог файл: {evaluator.log_path}")
        print(f"  Записей: {len(lines)}")
    else:
        print("⚠️ Лог файл не создан")

    print("\n" + "=" * 70)
    print("✅ ТЕСТ ЗАВЕРШЕН")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_ragas_evaluator())
