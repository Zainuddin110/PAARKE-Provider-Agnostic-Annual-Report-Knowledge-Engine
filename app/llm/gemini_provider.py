"""Google Gemini LLM provider adapter using the official `google-genai` SDK."""

from __future__ import annotations

from google import genai
from google.genai import types

from app.llm.base import LLMConfigurationError, LLMProvider, LLMProviderError, LLMRequest, LLMResult

_TRANSIENT_FALLBACK_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash-lite")


def _is_transient_capacity_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return "503" in msg or "504" in msg or "UNAVAILABLE" in msg or "DEADLINE_EXCEEDED" in msg


class GeminiProvider(LLMProvider):
    """Adapter for Google Gemini models (text/markdown context only; no PDF upload)."""

    def __init__(self, api_key: str | None, model: str = "gemini-3.6-flash", timeout_ms: int = 45000) -> None:
        if not api_key:
            raise LLMConfigurationError("GEMINI_API_KEY is not configured in .env")
        self._model = model
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: LLMRequest) -> LLMResult:
        config_kwargs: dict = {
            "system_instruction": request.system_prompt,
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
        }
        if request.json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        candidates = [self._model] + [m for m in _TRANSIENT_FALLBACK_MODELS if m != self._model]
        last_exc: Exception | None = None
        response = None
        used_model = self._model

        for idx, model_id in enumerate(candidates):
            try:
                response = self._client.models.generate_content(
                    model=model_id,
                    contents=request.user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                used_model = model_id
                break
            except Exception as exc:
                last_exc = exc
                has_next = idx < len(candidates) - 1
                if has_next and _is_transient_capacity_error(exc):
                    continue
                raise LLMProviderError(f"Google Gemini API error: {exc}") from exc

        if response is None:
            raise LLMProviderError(f"Google Gemini API error: {last_exc}")

        text = (getattr(response, "text", None) or "").strip()
        usage = {}
        meta = getattr(response, "usage_metadata", None)
        if meta:
            usage = {
                "prompt_tokens": getattr(meta, "prompt_token_count", None),
                "completion_tokens": getattr(meta, "candidates_token_count", None),
                "total_tokens": getattr(meta, "total_token_count", None),
            }
        return LLMResult(text=text, provider=self.provider_name, model=used_model, usage=usage)
