"""Unit tests for extractor.evaluation."""

from __future__ import annotations

from extractor.engine import AttemptRecord, ExtractionRecord
from extractor.evaluation import evaluate_batch
from extractor.schemas import InvoiceData, LineItem


def _sample_invoice(name: str = "Acme Inc", amount: float = 100.0) -> InvoiceData:
    return InvoiceData(
        invoice_number="INV-1",
        name=name,
        date="2026-11-05",
        currency="USD",
        amount=amount,
        items=[LineItem(description="Hosting", quantity=1, unit_price=100.0, line_total=100.0)],
    )


def test_evaluate_batch_computes_field_accuracies() -> None:
    gt = {
        "a.txt": _sample_invoice("Acme Inc", 100.0),
        "b.txt": _sample_invoice("Beta LLC", 200.0),
    }
    records = [
        ExtractionRecord(
            document_name="a.txt",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            success=True,
            data=_sample_invoice("  acme inc ", 100.0),
            attempts=[AttemptRecord(1, "{}", 10.0, 10, 10, 20, None)],
        ),
        ExtractionRecord(
            document_name="b.txt",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            success=True,
            data=_sample_invoice("Beta LLC", 999.0),
            attempts=[
                AttemptRecord(1, "bad", 10.0, 10, 10, 20, "err"),
                AttemptRecord(2, "{}", 10.0, 10, 10, 20, None),
            ],
        ),
    ]

    summary = evaluate_batch(records, gt)
    assert summary.total_documents == 2
    assert summary.valid_documents == 2
    assert summary.total_retries == 1
    assert summary.exact_document_matches == 1
    assert summary.field_accuracies["name"] == 100.0
    assert summary.field_accuracies["date"] == 100.0
    assert summary.field_accuracies["amount"] == 50.0
    assert summary.field_accuracies["items"] == 100.0
    assert summary.overall_core_accuracy_pct == 87.5
