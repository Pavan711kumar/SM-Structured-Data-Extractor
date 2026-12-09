"""Extraction engine with JSON parsing, Pydantic validation, and error-feedback retries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from extractor.client import RawLLMResult
from extractor.config import AppConfig
from extractor.prompts import build_extraction_prompt, build_retry_prompt
from extractor.schemas import InvoiceData


class CompletionProvider(Protocol):
    """Protocol implemented by LLMClient and deterministic test doubles."""

    def complete(self, system_instruction: str, user_prompt: str) -> RawLLMResult: ...


@dataclass(frozen=True)
class AttemptRecord:
    """Telemetry and validation outcome for a single extraction attempt."""

    attempt_number: int
    raw_output: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    validation_error: str | None = None


@dataclass(frozen=True)
class ExtractionRecord:
    """Final extraction result for one document including all validation retries."""

    document_name: str
    provider: str
    model: str
    success: bool
    data: InvoiceData | None
    attempts: list[AttemptRecord]
    error: str | None = None

    @property
    def retry_count(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def total_latency_ms(self) -> float:
        return round(sum(a.latency_ms for a in self.attempts), 2)

    @property
    def input_tokens(self) -> int:
        return sum(a.input_tokens or 0 for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.output_tokens or 0 for a in self.attempts)

    @property
    def total_tokens(self) -> int:
        return sum(a.total_tokens or 0 for a in self.attempts)


_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def parse_and_validate_invoice(raw_text: str) -> InvoiceData:
    """Parse JSON (stripping optional markdown fences) and validate via InvoiceData."""
    candidate = raw_text.strip()
    match = _FENCE_RE.match(candidate)
    if match:
        candidate = match.group(1).strip()

    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object at top level, got {type(parsed).__name__}.")
    return InvoiceData.model_validate(parsed)


def _format_validation_error(exc: Exception) -> str:
    if isinstance(exc, json.JSONDecodeError):
        return f"JSONDecodeError: {exc.msg} at line {exc.lineno}, column {exc.colno}."
    if isinstance(exc, ValidationError):
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
            for err in exc.errors()
        )
        return f"Pydantic ValidationError: {details}"
    return f"{exc.__class__.__name__}: {exc}"


def extract_invoice(
    *,
    document_text: str,
    document_name: str,
    config: AppConfig,
    client: CompletionProvider,
) -> ExtractionRecord:
    """Extract and validate InvoiceData, retrying with the validation error message on failure."""
    config.require_api_key()
    max_attempts = 1 + config.validation_max_retries
    attempts: list[AttemptRecord] = []

    sys_prompt, user_prompt = build_extraction_prompt(document_text)

    for attempt_idx in range(1, max_attempts + 1):
        raw = client.complete(sys_prompt, user_prompt)
        try:
            validated = parse_and_validate_invoice(raw.text)
            attempts.append(
                AttemptRecord(
                    attempt_number=attempt_idx,
                    raw_output=raw.text,
                    latency_ms=raw.latency_ms,
                    input_tokens=raw.input_tokens,
                    output_tokens=raw.output_tokens,
                    total_tokens=raw.total_tokens,
                    validation_error=None,
                )
            )
            return ExtractionRecord(
                document_name=document_name,
                provider=config.provider,
                model=config.model,
                success=True,
                data=validated,
                attempts=attempts,
                error=None,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            err_msg = _format_validation_error(exc)
            attempts.append(
                AttemptRecord(
                    attempt_number=attempt_idx,
                    raw_output=raw.text,
                    latency_ms=raw.latency_ms,
                    input_tokens=raw.input_tokens,
                    output_tokens=raw.output_tokens,
                    total_tokens=raw.total_tokens,
                    validation_error=err_msg,
                )
            )
            if attempt_idx < max_attempts:
                sys_prompt, user_prompt = build_retry_prompt(
                    document_text=document_text,
                    failed_output=raw.text,
                    error_message=err_msg,
                )
                continue

            return ExtractionRecord(
                document_name=document_name,
                provider=config.provider,
                model=config.model,
                success=False,
                data=None,
                attempts=attempts,
                error=err_msg,
            )

    raise RuntimeError("Unexpected validation loop termination.")
