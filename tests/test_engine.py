"""Unit tests for extractor.engine (validation retries with error feedback)."""

from __future__ import annotations

import json

from extractor.client import RawLLMResult
from extractor.config import AppConfig
from extractor.engine import extract_invoice, parse_and_validate_invoice


class _ScriptedClient:
    """Deterministic fake CompletionProvider returning scripted outputs."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_instruction: str, user_prompt: str) -> RawLLMResult:
        self.prompts.append((system_instruction, user_prompt))
        text = self._responses[len(self.prompts) - 1]
        return RawLLMResult(
            text=text,
            latency_ms=25.0,
            input_tokens=100,
            output_tokens=40,
            total_tokens=140,
        )


def test_parse_and_validate_strips_markdown_fences() -> None:
    fenced = """```json
    {
      "invoice_number": "INV-1",
      "name": "Acme Corp",
      "date": "2026-11-05",
      "currency": "USD",
      "amount": 50.0,
      "items": [{"description": "Service", "quantity": 1, "unit_price": 50.0, "line_total": 50.0}]
    }
    ```"""
    parsed = parse_and_validate_invoice(fenced)
    assert parsed.name == "Acme Corp"
    assert parsed.amount == 50.0


def test_extract_invoice_retries_with_validation_error_then_succeeds() -> None:
    bad_first = json.dumps(
        {
            "invoice_number": "INV-2",
            "name": "Acme Corp",
            "date": "11/05/2026",
            "currency": "USD",
            "amount": 100.0,
            "items": [{"description": "Audit", "quantity": 1, "unit_price": 100.0, "line_total": 100.0}],
        }
    )
    good_second = json.dumps(
        {
            "invoice_number": "INV-2",
            "name": "Acme Corp",
            "date": "2026-11-05",
            "currency": "USD",
            "amount": 100.0,
            "items": [{"description": "Audit", "quantity": 1, "unit_price": 100.0, "line_total": 100.0}],
        }
    )

    cfg = AppConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        base_url=None,
        validation_max_retries=2,
    )
    fake = _ScriptedClient([bad_first, good_second])
    record = extract_invoice(
        document_text="Vendor: Acme Corp\nDate: 11/05/2026\nAudit $100",
        document_name="sample.txt",
        config=cfg,
        client=fake,
    )

    assert record.success is True
    assert record.retry_count == 1
    assert len(record.attempts) == 2
    assert "YYYY-MM-DD" in (record.attempts[0].validation_error or "")
    assert "YYYY-MM-DD" in fake.prompts[1][1]
    assert record.total_tokens == 280


def test_extract_invoice_exhausts_validation_retries() -> None:
    cfg = AppConfig(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        base_url=None,
        validation_max_retries=1,
    )
    fake = _ScriptedClient(["not valid json", "{still broken"])
    record = extract_invoice(
        document_text="Invoice text",
        document_name="broken.txt",
        config=cfg,
        client=fake,
    )

    assert record.success is False
    assert record.data is None
    assert record.retry_count == 1
    assert "JSONDecodeError" in (record.error or "")
