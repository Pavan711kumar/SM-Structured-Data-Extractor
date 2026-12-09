"""Persistence for validated JSON outputs, CSV results, and accuracy reports."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from extractor.engine import ExtractionRecord
from extractor.evaluation import BenchmarkAccuracy, DocumentEvaluation
from extractor.schemas import InvoiceData

RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "document_name",
    "provider",
    "model",
    "schema_valid",
    "retry_count",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "extracted_invoice_number",
    "extracted_name",
    "extracted_date",
    "extracted_currency",
    "extracted_amount",
    "extracted_items_count",
    "extracted_items_json",
    "expected_name",
    "expected_date",
    "expected_amount",
    "name_match",
    "date_match",
    "amount_match",
    "items_match",
    "exact_document_match",
    "error",
)


@dataclass(frozen=True)
class BatchArtifacts:
    """Paths written by saving a batch extraction and evaluation run."""

    outputs_dir: Path
    results_csv_path: Path
    accuracy_csv_path: Path
    report_md_path: Path


def _safe_child(base_dir: Path, filename: str) -> Path:
    resolved_base = base_dir.resolve()
    target = (resolved_base / filename).resolve()
    if target.parent != resolved_base:
        raise ValueError(f"Path '{filename}' escapes target directory '{resolved_base}'.")
    return target


def save_validated_json(
    record: ExtractionRecord,
    outputs_dir: Path | str = Path("outputs"),
) -> Path | None:
    """Save validated InvoiceData JSON for a single document inside outputs_dir."""
    if not record.success or record.data is None:
        return None
    out_dir = Path(outputs_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(record.document_name).stem
    out_path = _safe_child(out_dir, f"{stem}.json")
    out_path.write_text(record.data.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def save_batch_results(
    *,
    records: Sequence[ExtractionRecord],
    ground_truth: Mapping[str, InvoiceData],
    accuracy: BenchmarkAccuracy,
    outputs_dir: Path | str = Path("outputs"),
    results_dir: Path | str = Path("results"),
) -> BatchArtifacts:
    """Write per-invoice JSONs, extraction_results.csv, accuracy_summary.csv, and Markdown report."""
    out_dir = Path(outputs_dir).resolve()
    res_dir = Path(results_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        save_validated_json(rec, out_dir)

    eval_by_doc: dict[str, DocumentEvaluation] = {
        e.document_name: e for e in accuracy.evaluations
    }

    results_csv = _safe_child(res_dir, "extraction_results.csv")
    with results_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            ev = eval_by_doc[rec.document_name]
            gt = ground_truth[rec.document_name]
            data = rec.data
            writer.writerow(
                {
                    "document_name": rec.document_name,
                    "provider": rec.provider,
                    "model": rec.model,
                    "schema_valid": rec.success,
                    "retry_count": rec.retry_count,
                    "latency_ms": rec.total_latency_ms,
                    "input_tokens": rec.input_tokens,
                    "output_tokens": rec.output_tokens,
                    "total_tokens": rec.total_tokens,
                    "extracted_invoice_number": data.invoice_number if data else "",
                    "extracted_name": data.name if data else "",
                    "extracted_date": data.date if data else "",
                    "extracted_currency": data.currency if data else "",
                    "extracted_amount": data.amount if data else "",
                    "extracted_items_count": len(data.items) if data else 0,
                    "extracted_items_json": (
                        json.dumps([i.model_dump() for i in data.items], ensure_ascii=False)
                        if data
                        else "[]"
                    ),
                    "expected_name": gt.name,
                    "expected_date": gt.date,
                    "expected_amount": gt.amount,
                    "name_match": ev.name_match,
                    "date_match": ev.date_match,
                    "amount_match": ev.amount_match,
                    "items_match": ev.items_exact_match,
                    "exact_document_match": ev.exact_document_match,
                    "error": rec.error or "",
                }
            )

    accuracy_csv = _safe_child(res_dir, "accuracy_summary.csv")
    with accuracy_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("field", "accuracy_pct"))
        writer.writeheader()
        for field_name, pct in accuracy.field_accuracies.items():
            writer.writerow({"field": field_name, "accuracy_pct": pct})
        writer.writerow({"field": "overall_core_4_fields", "accuracy_pct": accuracy.overall_core_accuracy_pct})
        writer.writerow({"field": "overall_all_6_fields", "accuracy_pct": accuracy.overall_all_fields_accuracy_pct})

    report_md = _safe_child(res_dir, "evaluation_report.md")
    lines = [
        "# Structured Data Extractor — Evaluation Report",
        "",
        f"- **Documents Evaluated:** {accuracy.total_documents}",
        f"- **Schema Valid Outputs:** {accuracy.valid_documents}/{accuracy.total_documents}",
        f"- **Validation Retries Triggered:** {accuracy.total_retries}",
        f"- **Exact Document Matches (all 6 fields):** {accuracy.exact_document_matches}/{accuracy.total_documents}",
        f"- **Core 4-Field Accuracy (`name`, `date`, `amount`, `items`):** {accuracy.overall_core_accuracy_pct}%",
        f"- **All 6-Field Accuracy:** {accuracy.overall_all_fields_accuracy_pct}%",
        "",
        "## Per-Field Accuracy",
        "",
        "| Field | Accuracy (%) |",
        "| --- | ---: |",
    ]
    for field_name, pct in accuracy.field_accuracies.items():
        lines.append(f"| `{field_name}` | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "## Per-Document Breakdown",
            "",
            "| Document | Valid JSON | Retries | Name | Date | Amount | Items | Exact Match |",
            "| --- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    mark = lambda ok: "PASS" if ok else "FAIL"
    for ev in accuracy.evaluations:
        lines.append(
            f"| `{ev.document_name}` | {mark(ev.schema_valid)} | {ev.retry_count} | "
            f"{mark(ev.name_match)} | {mark(ev.date_match)} | {mark(ev.amount_match)} | "
            f"{mark(ev.items_exact_match)} | {mark(ev.exact_document_match)} |"
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return BatchArtifacts(
        outputs_dir=out_dir,
        results_csv_path=results_csv,
        accuracy_csv_path=accuracy_csv,
        report_md_path=report_md,
    )
