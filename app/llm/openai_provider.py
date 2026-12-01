"""OpenAI LLM provider adapter using the official `openai` SDK."""

from __future__ import annotations

from openai import OpenAI

from app.llm.base import LLMConfigurationError, LLMProvider, LLMProviderError, LLMRequest, LLMResult


class OpenAIProvider(LLMProvider):
    """Adapter for OpenAI Chat Completions (text/markdown only)."""

    def __init__(self, api_key: str | None, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is not configured in .env")
        self._model = model
        self._client = OpenAI(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: LLMRequest) -> LLMResult:
        kwargs: dict = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise LLMProviderError(f"OpenAI API error: {exc}") from exc

        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        usage = {}
        if getattr(response, "usage", None):
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        return LLMResult(text=text, provider=self.provider_name, model=self._model, usage=usage)
