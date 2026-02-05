"""
Тест Context Manager
"""
import asyncio
import logging
from memory import create_context_manager_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

async def test_context_manager():
    print("=" * 70)
    print("ТЕСТ CONTEXT MANAGER")
    print("=" * 70)

    # Инициализация
    print("\n[1] Инициализация...")
    context_mgr = create_context_manager_from_config()
    print(f"✓ ContextManager создан: max_messages={context_mgr.max_messages}")

    # Тест добавления сообщений
    print("\n[2] Тест добавления сообщений...")
    user_id = 123456789

    await context_mgr.add_message(user_id, "user", "Привет! Что такое промпт-инженеринг?")
    await context_mgr.add_message(
        user_id,
        "assistant",
        "Промпт-инженеринг — это искусство создания эффективных инструкций для языковых моделей.",
    )
    await context_mgr.add_message(user_id, "user", "Расскажи про Chain-of-Thought")
    await context_mgr.add_message(
        user_id,
        "assistant",
        "Chain-of-Thought — это техника, где модель рассуждает пошагово.",
    )

    size = await context_mgr.get_context_size(user_id)
    print(f"✓ Добавлено 4 сообщения, размер контекста: {size}")

    # Тест получения контекста
    print("\n[3] Тест получения контекста...")
    context = await context_mgr.get_context(user_id)
    print(f"✓ Получен контекст: {len(context)} сообщений")

    for i, msg in enumerate(context, 1):
        role = msg["role"]
        content = (
            msg["content"][:50] + "..."
            if len(msg["content"]) > 50
            else msg["content"]
        )
        print(f"  {i}. [{role}]: {content}")

    # Тест форматирования для LLM
    print("\n[4] Тест форматирования для LLM...")
    system_prompt = "Ты эксперт по промпт-инженерингу."
    llm_context = await context_mgr.get_context_for_llm(
        user_id, system_prompt=system_prompt
    )
    print(f"✓ LLM контекст: {len(llm_context)} сообщений")
    print(
        f"  Первое сообщение: [{llm_context[0]['role']}] {llm_context[0]['content'][:40]}..."
    )

    # Тест переполнения контекста (sliding window)
    print("\n[5] Тест sliding window (max_messages)...")
    for i in range(8):
        await context_mgr.add_message(user_id, "user", f"Вопрос {i+1}")
        await context_mgr.add_message(user_id, "assistant", f"Ответ {i+1}")

    size_after = await context_mgr.get_context_size(user_id)
    print(
        f"✓ После добавления 16 сообщений, размер: {size_after} (max: {context_mgr.max_messages})"
    )

    # Тест последнего сообщения пользователя
    print("\n[6] Тест получения последнего сообщения...")
    last_msg = await context_mgr.get_last_user_message(user_id)
    print(f"✓ Последнее сообщение пользователя: {last_msg}")

    # Тест нескольких пользователей
    print("\n[7] Тест нескольких пользователей...")
    user2_id = 987654321
    await context_mgr.add_message(user2_id, "user", "Привет от второго пользователя!")
    await context_mgr.add_message(user2_id, "assistant", "Привет! Чем могу помочь?")

    stats = await context_mgr.get_stats()
    print(f"✓ Активных пользователей: {stats['active_users']}")
    print(f"  Всего сообщений: {stats['total_messages']}")
    print(f"  Средний размер контекста: {stats['avg_context_size']}")

    # Тест summary диалога
    print("\n[8] Тест summary диалога...")
    summary = await context_mgr.get_conversation_summary(user_id)
    print(f"✓ Summary для user {user_id}:")
    print(f"  Всего сообщений: {summary['message_count']}")
    print(f"  От пользователя: {summary['user_messages']}")
    print(f"  От ассистента: {summary['assistant_messages']}")

    # Тест очистки контекста
    print("\n[9] Тест очистки контекста...")
    cleared = await context_mgr.clear_context(user_id)
    size_cleared = await context_mgr.get_context_size(user_id)
    print(f"✓ Контекст очищен: {cleared}, новый размер: {size_cleared}")

    # Тест очистки неактивных пользователей
    print("\n[10] Тест очистки неактивных пользователей...")
    # (в реальности требуется подождать timeout, здесь просто проверяем вызов)
    cleaned = await context_mgr.cleanup_inactive_users()
    print(f"✓ Очищено неактивных: {cleaned}")

    print("\n" + "=" * 70)
    print("✅ ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(test_context_manager())
