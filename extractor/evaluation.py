"""Field-level accuracy evaluation against manual ground truth."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from extractor.engine import ExtractionRecord
from extractor.schemas import InvoiceData, LineItem


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def _items_match(predicted: Sequence[LineItem], expected: Sequence[LineItem]) -> bool:
    if len(predicted) != len(expected):
        return False
    for p_item, e_item in zip(predicted, expected):
        if _norm_text(p_item.description) != _norm_text(e_item.description):
            return False
        if abs(p_item.quantity - e_item.quantity) > 0.01:
            return False
        if abs(p_item.unit_price - e_item.unit_price) > 0.01:
            return False
        if abs(p_item.line_total - e_item.line_total) > 0.01:
            return False
    return True


@dataclass(frozen=True)
class DocumentEvaluation:
    """Per-document comparison between extracted InvoiceData and manual ground truth."""

    document_name: str
    schema_valid: bool
    retry_count: int
    invoice_number_match: bool
    name_match: bool
    date_match: bool
    currency_match: bool
    amount_match: bool
    items_count_match: bool
    items_exact_match: bool

    @property
    def core_fields_correct(self) -> int:
        """Count matches across the 4 core fields (name, date, amount, items)."""
        return sum(
            [
                self.name_match,
                self.date_match,
                self.amount_match,
                self.items_exact_match,
            ]
        )

    @property
    def all_fields_correct(self) -> int:
        """Count matches across all 6 tracked schema fields."""
        return sum(
            [
                self.invoice_number_match,
                self.name_match,
                self.date_match,
                self.currency_match,
                self.amount_match,
                self.items_exact_match,
            ]
        )

    @property
    def exact_document_match(self) -> bool:
        return self.all_fields_correct == 6


@dataclass(frozen=True)
class BenchmarkAccuracy:
    """Aggregated accuracy metrics across all evaluated documents."""

    total_documents: int
    valid_documents: int
    total_retries: int
    exact_document_matches: int
    field_accuracies: dict[str, float]
    overall_core_accuracy_pct: float
    overall_all_fields_accuracy_pct: float
    evaluations: list[DocumentEvaluation]


def load_ground_truth(path: Path | str) -> dict[str, InvoiceData]:
    """Load and validate manual ground truth annotations from JSON."""
    gt_path = Path(path)
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Ground truth JSON must be a non-empty mapping of filename -> invoice object.")
    return {name: InvoiceData.model_validate(payload) for name, payload in raw.items()}


def evaluate_record(
    record: ExtractionRecord,
    expected: InvoiceData,
) -> DocumentEvaluation:
    """Compare one ExtractionRecord against its expected InvoiceData."""
    if not record.success or record.data is None:
        return DocumentEvaluation(
            document_name=record.document_name,
            schema_valid=False,
            retry_count=record.retry_count,
            invoice_number_match=False,
            name_match=False,
            date_match=False,
            currency_match=False,
            amount_match=False,
            items_count_match=False,
            items_exact_match=False,
        )

    pred = record.data
    return DocumentEvaluation(
        document_name=record.document_name,
        schema_valid=True,
        retry_count=record.retry_count,
        invoice_number_match=_norm_text(pred.invoice_number) == _norm_text(expected.invoice_number),
        name_match=_norm_text(pred.name) == _norm_text(expected.name),
        date_match=pred.date == expected.date,
        currency_match=pred.currency == expected.currency,
        amount_match=abs(pred.amount - expected.amount) <= 0.01,
        items_count_match=len(pred.items) == len(expected.items),
        items_exact_match=_items_match(pred.items, expected.items),
    )


def evaluate_batch(
    records: Sequence[ExtractionRecord],
    ground_truth: Mapping[str, InvoiceData],
) -> BenchmarkAccuracy:
    """Compute per-field and overall accuracy across a batch of extractions."""
    if not records:
        raise ValueError("Cannot evaluate an empty list of extraction records.")

    evals: list[DocumentEvaluation] = []
    for rec in records:
        if rec.document_name not in ground_truth:
            raise KeyError(f"Missing ground truth entry for '{rec.document_name}'.")
        evals.append(evaluate_record(rec, ground_truth[rec.document_name]))

    n = len(evals)
    pct = lambda count: round((count / n) * 100.0, 2)

    field_accuracies = {
        "invoice_number": pct(sum(e.invoice_number_match for e in evals)),
        "name": pct(sum(e.name_match for e in evals)),
        "date": pct(sum(e.date_match for e in evals)),
        "currency": pct(sum(e.currency_match for e in evals)),
        "amount": pct(sum(e.amount_match for e in evals)),
        "items_count": pct(sum(e.items_count_match for e in evals)),
        "items": pct(sum(e.items_exact_match for e in evals)),
    }

    overall_core = round((sum(e.core_fields_correct for e in evals) / (n * 4)) * 100.0, 2)
    overall_all = round((sum(e.all_fields_correct for e in evals) / (n * 6)) * 100.0, 2)

    return BenchmarkAccuracy(
        total_documents=n,
        valid_documents=sum(1 for e in evals if e.schema_valid),
        total_retries=sum(e.retry_count for e in evals),
        exact_document_matches=sum(1 for e in evals if e.exact_document_match),
        field_accuracies=field_accuracies,
        overall_core_accuracy_pct=overall_core,
        overall_all_fields_accuracy_pct=overall_all,
        evaluations=evals,
    )
