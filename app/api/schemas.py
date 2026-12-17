from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: str
    content: str | None = None

    # Разрешаем любые дополнительные поля OpenAI (name, tool_calls и т. д.),
    # чтобы прокси прозрачно прокидывал их дальше без потери данных
    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(BaseModel):
    model: str = "mock-gpt"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False

    # Пропускаем temperature, max_tokens, top_p и любые другие параметры OpenAI API
    model_config = ConfigDict(extra="allow")