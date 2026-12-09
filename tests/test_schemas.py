"""Unit tests for extractor.schemas and ground truth validity."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from extractor.evaluation import load_ground_truth
from extractor.schemas import InvoiceData, LineItem


def test_valid_invoice_schema() -> None:
    invoice = InvoiceData(
        invoice_number="INV-1",
        name="  Nimbus Cloud  ",
        date="2026-11-05",
        currency="usd",
        amount=140.0,
        items=[
            LineItem(
                description="GPU Compute",
                quantity=2,
                unit_price=70.0,
                line_total=140.0,
            )
        ],
    )
    assert invoice.name == "Nimbus Cloud"
    assert invoice.currency == "USD"
    assert invoice.date == "2026-11-05"


def test_rejects_invalid_date_negative_amount_and_extra_keys() -> None:
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        InvoiceData(
            name="Vendor",
            date="2026-02-30",
            currency="USD",
            amount=10.0,
            items=[LineItem(description="A", quantity=1, unit_price=10.0, line_total=10.0)],
        )

    with pytest.raises(ValidationError):
        InvoiceData(
            name="Vendor",
            date="2026-11-05",
            currency="USD",
            amount=-5.0,
            items=[LineItem(description="A", quantity=1, unit_price=10.0, line_total=10.0)],
        )

    with pytest.raises(ValidationError):
        InvoiceData(
            name="Vendor",
            date="2026-11-05",
            currency="USD",
            amount=10.0,
            items=[],
        )

    with pytest.raises(ValidationError):
        InvoiceData(
            name="Vendor",
            date="2026-11-05",
            currency="USD",
            amount=10.0,
            items=[LineItem(description="A", quantity=1, unit_price=10.0, line_total=10.0)],
            unexpected_field="nope",  # type: ignore[call-arg]
        )


def test_line_item_math_validation() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        LineItem(description="Widget", quantity=2, unit_price=50.0, line_total=999.0)


def test_all_10_ground_truth_records_validate_against_schema() -> None:
    gt_path = Path(__file__).resolve().parent.parent / "samples" / "ground_truth.json"
    gt = load_ground_truth(gt_path)
    assert len(gt) == 10
    for i in range(1, 11):
        assert f"invoice_{i:02d}.txt" in gt
