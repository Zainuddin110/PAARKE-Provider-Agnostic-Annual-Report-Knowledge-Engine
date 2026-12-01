"""Tests for provider-agnostic LLM adapter switching via .env/config."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMConfigurationError, LLMProvider, LLMRequest
from app.llm.factory import create_llm_provider
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider


def test_provider_switching_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai\n"
        "OPENAI_API_KEY=sk-test-openai\n"
        "GEMINI_API_KEY=gm-test-gemini\n"
        "ANTHROPIC_API_KEY=ant-test-anthropic\n",
        encoding="utf-8",
    )

    with patch("app.llm.openai_provider.OpenAI"), patch("app.llm.gemini_provider.genai.Client"), patch(
        "app.llm.anthropic_provider.Anthropic"
    ):
        settings = Settings.from_env(env_file=env_file, override=True)
        p_openai = create_llm_provider(settings)
        assert isinstance(p_openai, LLMProvider)
        assert isinstance(p_openai, OpenAIProvider)
        assert p_openai.provider_name == "openai"

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        settings_gemini = Settings.from_env(env_file=env_file, override=False)
        p_gemini = create_llm_provider(settings_gemini)
        assert isinstance(p_gemini, GeminiProvider)
        assert p_gemini.provider_name == "gemini"

        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        settings_anth = Settings.from_env(env_file=env_file, override=False)
        p_anth = create_llm_provider(settings_anth)
        assert isinstance(p_anth, AnthropicProvider)
        assert p_anth.provider_name == "anthropic"


def test_missing_api_key_raises_clear_configuration_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=gemini\n", encoding="utf-8")

    settings = Settings.from_env(env_file=env_file, override=True)
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        create_llm_provider(settings)


def test_adapters_invoke_official_sdks_with_text_only() -> None:
    req = LLMRequest(system_prompt="sys", user_prompt="usr", temperature=0.0, max_tokens=256)

    with patch("app.llm.openai_provider.OpenAI") as mock_oai:
        mock_oai.return_value.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content='{"found": true}'))],
            usage=MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        res = OpenAIProvider(api_key="sk-x", model="gpt-4o-mini").generate(req)
        assert res.text == '{"found": true}'
        assert res.provider == "openai"

    with patch("app.llm.gemini_provider.genai.Client") as mock_gem:
        mock_gem.return_value.models.generate_content.return_value = MagicMock(
            text='{"found": true}',
            usage_metadata=MagicMock(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
        )
        res = GeminiProvider(api_key="gm-x", model="gemini-2.5-flash").generate(req)
        assert res.text == '{"found": true}'
        assert res.provider == "gemini"

    with patch("app.llm.anthropic_provider.Anthropic") as mock_ant:
        mock_ant.return_value.messages.create.return_value = MagicMock(
            content=[MagicMock(text='{"found": true}')],
            usage=MagicMock(input_tokens=10, output_tokens=5),
        )
        res = AnthropicProvider(api_key="ant-x", model="claude-sonnet-4-20250514").generate(req)
        assert res.text == '{"found": true}'
        assert res.provider == "anthropic"


def test_api_key_override_takes_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_PROVIDER=openai\n", encoding="utf-8")
    settings = Settings.from_env(env_file=env_file, override=True)

    with patch("app.llm.openai_provider.OpenAI") as mock_oai:
        provider = create_llm_provider(settings, provider_override="openai", api_key_override="sk-pasted-session")
        assert provider.provider_name == "openai"
        mock_oai.assert_called_once_with(api_key="sk-pasted-session")
