"""Application configuration loaded strictly from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Typed configuration for extraction, retrieval, LLM providers, and server."""

    llm_provider: str
    openai_api_key: str | None
    openai_model: str
    gemini_api_key: str | None
    gemini_model: str
    anthropic_api_key: str | None
    anthropic_model: str
    max_chunk_chars: int
    chunk_overlap_chars: int
    top_k_chunks: int
    llm_temperature: float
    llm_max_tokens: int
    data_dir: Path
    host: str
    port: int

    @classmethod
    def from_env(cls, env_file: str | Path | None = None, override: bool = True) -> "Settings":
        """Load configuration from `.env` and OS environment variables."""
        target_env = Path(env_file) if env_file else PROJECT_ROOT / ".env"
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=override)
        else:
            load_dotenv(override=override)

        data_dir_raw = os.getenv("DATA_DIR", "data").strip() or "data"
        data_dir = Path(data_dir_raw)
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir

        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "openai").strip().lower(),
            openai_api_key=_clean_key(os.getenv("OPENAI_API_KEY")),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            gemini_api_key=_clean_key(os.getenv("GEMINI_API_KEY")),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip(),
            anthropic_api_key=_clean_key(os.getenv("ANTHROPIC_API_KEY")),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip(),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "2400")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "250")),
            top_k_chunks=int(os.getenv("TOP_K_CHUNKS", "8")),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "2048")),
            data_dir=data_dir,
            host=os.getenv("HOST", "127.0.0.1").strip(),
            port=int(os.getenv("PORT", "8000")),
        )

    def configured_providers(self) -> dict[str, dict[str, str | bool]]:
        """Return availability status (without exposing secrets) for each supported provider."""
        return {
            "openai": {
                "configured": bool(self.openai_api_key),
                "model": self.openai_model,
            },
            "gemini": {
                "configured": bool(self.gemini_api_key),
                "model": self.gemini_model,
            },
            "anthropic": {
                "configured": bool(self.anthropic_api_key),
                "model": self.anthropic_model,
            },
        }


def _clean_key(value: str | None) -> str | None:
    """Return None for empty or placeholder API keys."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped or stripped.startswith("your_") and stripped.endswith("_here"):
        return None
    return stripped
