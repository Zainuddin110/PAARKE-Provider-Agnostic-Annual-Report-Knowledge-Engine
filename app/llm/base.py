"""Abstract Base Class and shared request/response types for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMConfigurationError(ValueError):
    """Raised when an LLM provider is unknown or missing its API key in .env."""


class LLMProviderError(RuntimeError):
    """Raised when an upstream LLM API call fails."""


@dataclass(frozen=True)
class LLMRequest:
    """Normalized text-only prompt request passed to any LLMProvider implementation."""

    system_prompt: str
    user_prompt: str
    temperature: float = 0.0
    max_tokens: int = 2048
    json_mode: bool = True


@dataclass(frozen=True)
class LLMResult:
    """Normalized response returned by any LLMProvider implementation."""

    text: str
    provider: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract adapter decoupling the QA Engine from specific LLM SDKs."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g., 'openai', 'gemini', 'anthropic')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier for this provider."""

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResult:
        """Execute a text-only completion request and return normalized output."""
