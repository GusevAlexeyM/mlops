"""Диалог о недвижимости через локальный генератор Haystack."""

from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.ollama import OllamaChatGenerator

SYSTEM_PROMPT = (
    "Ты помощник сервиса оценки квартир. Отвечай кратко на русском языке. "
    "Объясняй параметры квартиры и работу модели. Не придумывай цену. "
    "Для расчёта цены предложи воспользоваться формой оценки."
)


def answer(messages, model, url):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 11 or len(messages) % 2 == 0:
        raise ValueError("Нужен вопрос и до пяти предыдущих пар сообщений.")

    conversation = [ChatMessage.from_system(SYSTEM_PROMPT)]
    for index, message in enumerate(messages):
        role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("Ожидается чередование вопросов и ответов.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > 2000:
            raise ValueError("Длина сообщения должна быть от 1 до 2000 символов.")
        create = ChatMessage.from_user if role == "user" else ChatMessage.from_assistant
        conversation.append(create(content.strip()))

    generator = OllamaChatGenerator(
        model=model, url=url, generation_kwargs={"temperature": 0.1, "num_predict": 256},
    )
    replies = generator.run(messages=conversation)["replies"]
    if not replies or not replies[0].text:
        raise RuntimeError("Ollama вернул пустой ответ.")
    return replies[0].text
