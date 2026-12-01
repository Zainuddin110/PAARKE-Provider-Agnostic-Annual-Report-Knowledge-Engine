"""Anthropic Claude LLM provider adapter using the official `anthropic` SDK."""

from __future__ import annotations

from anthropic import Anthropic

from app.llm.base import LLMConfigurationError, LLMProvider, LLMProviderError, LLMRequest, LLMResult


class AnthropicProvider(LLMProvider):
    """Adapter for Anthropic Claude Messages API (text/markdown context only)."""

    def __init__(self, api_key: str | None, model: str = "claude-sonnet-4-20250514") -> None:
        if not api_key:
            raise LLMConfigurationError("ANTHROPIC_API_KEY is not configured in .env")
        self._model = model
        self._client = Anthropic(api_key=api_key)

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: LLMRequest) -> LLMResult:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                system=request.system_prompt,
                messages=[{"role": "user", "content": request.user_prompt}],
            )
        except Exception as exc:
            raise LLMProviderError(f"Anthropic API error: {exc}") from exc

        parts = []
        for block in getattr(response, "content", []) or []:
            txt = getattr(block, "text", None)
            if txt:
                parts.append(txt)
        text = "\n".join(parts).strip()

        usage = {}
        raw_usage = getattr(response, "usage", None)
        if raw_usage:
            usage = {
                "prompt_tokens": getattr(raw_usage, "input_tokens", None),
                "completion_tokens": getattr(raw_usage, "output_tokens", None),
            }
        return LLMResult(text=text, provider=self.provider_name, model=self._model, usage=usage)
