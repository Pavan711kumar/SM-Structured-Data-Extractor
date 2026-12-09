"""Unit tests for extractor.storage."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from extractor.engine import AttemptRecord, ExtractionRecord
from extractor.evaluation import evaluate_batch
from extractor.schemas import InvoiceData, LineItem
from extractor.storage import save_batch_results


def test_save_batch_results_writes_json_csv_and_report(tmp_path: Path) -> None:
    expected = InvoiceData(
        invoice_number="INV-10",
        name="Vendor Co",
        date="2026-11-10",
        currency="USD",
        amount=50.0,
        items=[LineItem(description="Plan", quantity=1, unit_price=50.0, line_total=50.0)],
    )
    gt = {"invoice_01.txt": expected}
    rec = ExtractionRecord(
        document_name="invoice_01.txt",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        success=True,
        data=expected,
        attempts=[AttemptRecord(1, "{}", 50.0, 20, 30, 50, None)],
    )
    accuracy = evaluate_batch([rec], gt)

    artifacts = save_batch_results(
        records=[rec],
        ground_truth=gt,
        accuracy=accuracy,
        outputs_dir=tmp_path / "outputs",
        results_dir=tmp_path / "results",
    )

    out_json = tmp_path / "outputs" / "invoice_01.json"
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["name"] == "Vendor Co"

    assert artifacts.results_csv_path.is_file()
    with artifacts.results_csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["extracted_name"] == "Vendor Co"
    assert rows[0]["amount_match"] == "True"

    assert artifacts.accuracy_csv_path.is_file()
    assert artifacts.report_md_path.is_file()
