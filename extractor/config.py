"""Configuration loading and validation with secure API key handling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "ollama")
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

_PLACEHOLDER_KEYS: set[str] = {
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your-api-key-here",
    "changeme",
}


class ConfigError(ValueError):
    """Raised when configuration or environment settings are invalid."""


def mask_secret(value: str | None) -> str:
    """Mask secret values for safe terminal or log display."""
    if not value or not value.strip():
        return "<not set>"
    cleaned = value.strip()
    if len(cleaned) <= 4:
        return "****"
    return f"****{cleaned[-4:]}"


def _parse_float(raw: str, name: str, min_val: float, max_val: float) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a valid number, got {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ConfigError(f"{name} must be between {min_val} and {max_val}, got {val}.")
    return val


def _parse_int(raw: str, name: str, min_val: int, max_val: int) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a valid integer, got {raw!r}.") from exc
    if not (min_val <= val <= max_val):
        raise ConfigError(f"{name} must be between {min_val} and {max_val}, got {val}.")
    return val


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration for the Structured Data Extractor."""

    provider: str
    model: str
    api_key: str | None
    base_url: str | None
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout_seconds: float = 30.0
    max_retries: int = 2
    validation_max_retries: int = 2

    def require_api_key(self) -> str:
        """Ensure an API key is configured when required by the provider."""
        if self.provider == "ollama":
            return (self.api_key or "ollama").strip()
        if not self.api_key or not self.api_key.strip():
            env_name = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            raise ConfigError(
                f"Missing API key for provider '{self.provider}'. "
                f"Set {env_name} in your .env file or environment."
            )
        cleaned = self.api_key.strip()
        if cleaned.lower() in _PLACEHOLDER_KEYS:
            env_name = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            raise ConfigError(
                f"{env_name} still contains a placeholder value. "
                "Replace it with a real API key in your .env file."
            )
        return cleaned


def load_config(
    *,
    env_file: Path | str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    temperature_override: float | None = None,
    max_tokens_override: int | None = None,
    timeout_override: float | None = None,
    max_retries_override: int | None = None,
    validation_retries_override: int | None = None,
) -> AppConfig:
    """Load configuration from environment variables and optional .env file."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    raw_provider = (provider_override or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if raw_provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Unsupported LLM_PROVIDER '{raw_provider}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    if raw_provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        env_model = os.getenv("GEMINI_MODEL")
        base_url = None
    elif raw_provider == "ollama":
        api_key = os.getenv("OLLAMA_API_KEY") or "ollama"
        env_model = os.getenv("OLLAMA_MODEL")
        raw_base = os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        base_url = raw_base.strip()
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        env_model = os.getenv("OPENAI_MODEL")
        raw_base = os.getenv("OPENAI_BASE_URL")
        base_url = raw_base.strip() if raw_base and raw_base.strip() else None

    model = (model_override or env_model or DEFAULT_MODELS[raw_provider]).strip()
    if not model:
        raise ConfigError("Model name cannot be empty.")

    temperature = (
        _parse_float(str(temperature_override), "temperature", 0.0, 2.0)
        if temperature_override is not None
        else _parse_float(os.getenv("LLM_TEMPERATURE", "0.1"), "LLM_TEMPERATURE", 0.0, 2.0)
    )
    max_tokens = (
        _parse_int(str(max_tokens_override), "max_tokens", 64, 32768)
        if max_tokens_override is not None
        else _parse_int(os.getenv("LLM_MAX_TOKENS", "1024"), "LLM_MAX_TOKENS", 64, 32768)
    )
    timeout_seconds = (
        _parse_float(str(timeout_override), "timeout_seconds", 1.0, 300.0)
        if timeout_override is not None
        else _parse_float(os.getenv("LLM_TIMEOUT_SECONDS", "30"), "LLM_TIMEOUT_SECONDS", 1.0, 300.0)
    )
    max_retries = (
        _parse_int(str(max_retries_override), "max_retries", 0, 5)
        if max_retries_override is not None
        else _parse_int(os.getenv("LLM_MAX_RETRIES", "2"), "LLM_MAX_RETRIES", 0, 5)
    )
    validation_max_retries = (
        _parse_int(str(validation_retries_override), "validation_max_retries", 0, 5)
        if validation_retries_override is not None
        else _parse_int(os.getenv("VALIDATION_MAX_RETRIES", "2"), "VALIDATION_MAX_RETRIES", 0, 5)
    )

    return AppConfig(
        provider=raw_provider,
        model=model,
        api_key=api_key.strip() if api_key else None,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        validation_max_retries=validation_max_retries,
    )
