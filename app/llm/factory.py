"""Provider factory that instantiates the configured LLM adapter."""

from __future__ import annotations

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMConfigurationError, LLMProvider
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider

SUPPORTED_PROVIDERS = ("openai", "gemini", "anthropic")


def create_llm_provider(
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
    api_key_override: str | None = None,
) -> LLMProvider:
    """Instantiate the selected LLMProvider adapter based on env/config."""
    selected = (provider_override or settings.llm_provider).strip().lower()
    override_key = api_key_override.strip() if api_key_override and api_key_override.strip() else None

    if selected == "openai":
        return OpenAIProvider(
            api_key=override_key or settings.openai_api_key,
            model=model_override or settings.openai_model,
        )
    if selected == "gemini":
        return GeminiProvider(
            api_key=override_key or settings.gemini_api_key,
            model=model_override or settings.gemini_model,
        )
    if selected == "anthropic":
        return AnthropicProvider(
            api_key=override_key or settings.anthropic_api_key,
            model=model_override or settings.anthropic_model,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{selected}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}"
    )
