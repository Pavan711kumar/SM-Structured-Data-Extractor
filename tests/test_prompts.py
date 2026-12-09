"""Unit tests for extractor.prompts."""

from __future__ import annotations

import pytest

from extractor.prompts import (
    MAX_DOCUMENT_LENGTH,
    build_extraction_prompt,
    build_retry_prompt,
    validate_document_text,
)


def test_validate_document_text_bounds() -> None:
    assert validate_document_text("  Invoice text\x00 ") == "Invoice text"
    with pytest.raises(ValueError, match="empty"):
        validate_document_text("   ")
    with pytest.raises(ValueError, match="maximum length"):
        validate_document_text("a" * (MAX_DOCUMENT_LENGTH + 1))


def test_build_extraction_prompt_embeds_schema_and_delimiters() -> None:
    sys_p, usr_p = build_extraction_prompt("Vendor: Acme\nTotal: $10.00")
    assert "valid JSON" in sys_p
    assert "<document>" in usr_p
    assert "Vendor: Acme" in usr_p
    assert '"properties"' in usr_p


def test_build_retry_prompt_includes_error_and_previous_output() -> None:
    sys_p, usr_p = build_retry_prompt(
        "Vendor: Acme\nTotal: $10.00",
        '{"name": "Acme", "date": "bad-date"}',
        "Pydantic ValidationError: date: invalid format",
    )
    assert "repair" in sys_p.lower()
    assert "Pydantic ValidationError: date: invalid format" in usr_p
    assert '"bad-date"' in usr_p
