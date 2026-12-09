"""Unified LLM client for Gemini, OpenAI-compatible APIs, and local Ollama."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import openai

from extractor.config import AppConfig

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUS_CODES: frozenset[int] = frozenset({401, 403})


class LLMClientError(RuntimeError):
    """Raised on unrecoverable authentication, configuration, or exhausted transport failures."""


@dataclass(frozen=True)
class RawLLMResult:
    """Raw completion text and usage metadata from a single LLM call."""

    text: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


def _sanitize_error_message(exc: Exception, api_key: str | None) -> str:
    msg = str(exc) or exc.__class__.__name__
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "[REDACTED]")
    return f"{exc.__class__.__name__}: {msg}"


def _is_retryable_genai_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _RETRYABLE_STATUS_CODES
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


def _is_auth_genai_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _AUTH_STATUS_CODES
    return False


def _is_retryable_openai_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
        ),
    ):
        return True
    if isinstance(exc, openai.APIStatusError):
        return getattr(exc, "status_code", None) in _RETRYABLE_STATUS_CODES
    return False


class LLMClient:
    """Executes prompts against Gemini, OpenAI, or Ollama with bounded transient retries."""

    def __init__(
        self,
        config: AppConfig,
        *,
        gemini_client: Any | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self._config = config
        self._gemini_client = gemini_client
        self._openai_client = openai_client

    def _get_gemini_client(self, api_key: str) -> Any:
        if self._gemini_client is None:
            timeout_ms = int(self._config.timeout_seconds * 1000)
            self._gemini_client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )
        return self._gemini_client

    def _get_openai_client(self, api_key: str) -> Any:
        if self._openai_client is None:
            kwargs: dict[str, Any] = {
                "api_key": api_key,
                "timeout": self._config.timeout_seconds,
                "max_retries": 0,
            }
            if self._config.base_url:
                kwargs["base_url"] = self._config.base_url
            self._openai_client = openai.OpenAI(**kwargs)
        return self._openai_client

    def _call_gemini(
        self,
        system_instruction: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, int | None, int | None, int | None]:
        client = self._get_gemini_client(api_key)
        response = client.models.generate_content(
            model=self._config.model,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self._config.temperature,
                max_output_tokens=self._config.max_tokens,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        usage = getattr(response, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", None) if usage else None
        out_tok = getattr(usage, "candidates_token_count", None) if usage else None
        tot_tok = getattr(usage, "total_token_count", None) if usage else None
        return text, in_tok, out_tok, tot_tok

    def _call_openai(
        self,
        system_instruction: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, int | None, int | None, int | None]:
        client = self._get_openai_client(api_key)
        completion = client.chat.completions.create(
            model=self._config.model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )
        text = ""
        if getattr(completion, "choices", None):
            msg = completion.choices[0].message
            text = (getattr(msg, "content", None) or "").strip()
        usage = getattr(completion, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        tot_tok = getattr(usage, "total_tokens", None) if usage else None
        return text, in_tok, out_tok, tot_tok

    def complete(self, system_instruction: str, user_prompt: str) -> RawLLMResult:
        """Send a prompt pair to the configured LLM with retries on transient errors."""
        api_key = self._config.require_api_key()
        max_attempts = self._config.max_retries + 1
        start = time.perf_counter()

        for attempt in range(1, max_attempts + 1):
            try:
                if self._config.provider == "gemini":
                    text, in_tok, out_tok, tot_tok = self._call_gemini(
                        system_instruction, user_prompt, api_key
                    )
                else:
                    text, in_tok, out_tok, tot_tok = self._call_openai(
                        system_instruction, user_prompt, api_key
                    )
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return RawLLMResult(
                    text=text,
                    latency_ms=elapsed_ms,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                )
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise LLMClientError(
                    f"Authentication failed for provider '{self._config.provider}': "
                    f"{_sanitize_error_message(exc, api_key)}"
                ) from exc
            except Exception as exc:  # noqa: BLE001
                if self._config.provider == "gemini" and _is_auth_genai_error(exc):
                    raise LLMClientError(
                        f"Authentication failed for provider 'gemini': "
                        f"{_sanitize_error_message(exc, api_key)}"
                    ) from exc

                retryable = (
                    _is_retryable_genai_error(exc)
                    if self._config.provider == "gemini"
                    else _is_retryable_openai_error(exc)
                )
                if retryable and attempt < max_attempts:
                    delay = min(8.0, (2 ** (attempt - 1)) * 0.5) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "Transient API error (attempt %d/%d); retrying in %.2fs: %s",
                        attempt,
                        max_attempts,
                        delay,
                        _sanitize_error_message(exc, api_key),
                    )
                    time.sleep(delay)
                    continue

                raise LLMClientError(
                    f"LLM call failed after {attempt} attempt(s): "
                    f"{_sanitize_error_message(exc, api_key)}"
                ) from exc

        raise LLMClientError("Unexpected retry loop termination.")
