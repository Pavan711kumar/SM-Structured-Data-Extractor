"""CLI integration tests for Task 2."""

from __future__ import annotations

import io
import json
from pathlib import Path

from rich.console import Console

from extractor.cli import main
from extractor.client import RawLLMResult


def _buffer_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, width=100), buf


def test_cli_schema_command() -> None:
    console, buf = _buffer_console()
    code = main(["schema"], console=console)
    assert code == 0
    out = buf.getvalue()
    assert "InvoiceData" in out
    assert "items" in out


def test_cli_config_check_masks_key(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSecret1234WXYZ")
    console, buf = _buffer_console()
    code = main(["config-check"], console=console)
    assert code == 0
    out = buf.getvalue()
    assert "****WXYZ" in out
    assert "AIzaSecret1234WXYZ" not in out


def test_cli_extract_single_mocked(monkeypatch, tmp_path: Path) -> None:
    sample = tmp_path / "invoice_test.txt"
    sample.write_text("Vendor: TestCo\nDate: 2026-12-01\nTotal: $20.00", encoding="utf-8")

    payload = json.dumps(
        {
            "invoice_number": "T-1",
            "name": "TestCo",
            "date": "2026-12-01",
            "currency": "USD",
            "amount": 20.0,
            "items": [{"description": "Item A", "quantity": 1, "unit_price": 20.0, "line_total": 20.0}],
        }
    )

    class _FakeLLMClient:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def complete(self, sys_p: str, usr_p: str) -> RawLLMResult:
            return RawLLMResult(text=payload, latency_ms=15.0, input_tokens=10, output_tokens=15, total_tokens=25)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-9999")
    monkeypatch.setattr("extractor.client.LLMClient", _FakeLLMClient)

    console, buf = _buffer_console()
    out_dir = tmp_path / "outputs"
    code = main(
        ["extract", str(sample), "--outputs-dir", str(out_dir)],
        console=console,
    )
    assert code == 0
    assert (out_dir / "invoice_test.json").is_file()
    assert "TestCo" in buf.getvalue()
