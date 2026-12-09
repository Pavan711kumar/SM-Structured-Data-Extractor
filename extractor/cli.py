"""Command-line interface for the Structured Data Extractor."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from extractor.config import ConfigError, SUPPORTED_PROVIDERS, load_config, mask_secret
from extractor.engine import ExtractionRecord, extract_invoice
from extractor.evaluation import evaluate_batch, load_ground_truth
from extractor.schemas import get_invoice_json_schema
from extractor.storage import save_batch_results, save_validated_json


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="LLM provider override ('gemini', 'openai', or 'ollama').",
    )
    parser.add_argument("--model", default=None, help="Model name override.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Max output tokens.")
    parser.add_argument("--timeout", type=float, default=None, help="Request timeout (s).")
    parser.add_argument("--max-retries", type=int, default=None, help="Transient API retries.")
    parser.add_argument(
        "--validation-retries",
        type=int,
        default=None,
        help="Max schema-validation error-feedback retries.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")


def build_parser() -> argparse.ArgumentParser:
    """Create the Task 2 CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="structured-extractor",
        description="Extract structured invoice JSON with Pydantic validation and error-feedback retries.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("schema", help="Display the Pydantic InvoiceData JSON Schema.")

    cfg_parser = subparsers.add_parser(
        "config-check",
        help="Display active configuration with masked API key.",
    )
    cfg_parser.add_argument("--provider", choices=SUPPORTED_PROVIDERS, default=None)
    cfg_parser.add_argument("--model", default=None)

    ext_parser = subparsers.add_parser(
        "extract",
        help="Extract and validate structured JSON from a single invoice text file.",
    )
    ext_parser.add_argument("file", help="Path to the input invoice text file.")
    ext_parser.add_argument("--outputs-dir", default="outputs", help="Directory for validated JSON.")
    ext_parser.add_argument("--no-save", action="store_true", help="Skip saving JSON output.")
    _add_runtime_args(ext_parser)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Extract all sample invoices, compute accuracy vs ground truth, and export CSVs.",
    )
    eval_parser.add_argument("--samples-dir", default="samples", help="Directory containing *.txt samples.")
    eval_parser.add_argument(
        "--ground-truth",
        default="samples/ground_truth.json",
        help="Path to manual ground truth JSON.",
    )
    eval_parser.add_argument("--outputs-dir", default="outputs", help="Directory for validated JSONs.")
    eval_parser.add_argument("--results-dir", default="results", help="Directory for CSV and Markdown outputs.")
    eval_parser.add_argument("--no-save", action="store_true", help="Skip writing output files.")
    _add_runtime_args(eval_parser)

    return parser


def _load_config_from_args(args: argparse.Namespace):
    return load_config(
        provider_override=args.provider,
        model_override=args.model,
        temperature_override=getattr(args, "temperature", None),
        max_tokens_override=getattr(args, "max_tokens", None),
        timeout_override=getattr(args, "timeout", None),
        max_retries_override=getattr(args, "max_retries", None),
        validation_retries_override=getattr(args, "validation_retries", None),
    )


def _render_single_record(rec: ExtractionRecord, console: Console) -> None:
    status = "[green]VALID[/green]" if rec.success else "[red]FAILED[/red]"
    console.print(
        Panel.fit(
            f"[bold]Document:[/bold] {rec.document_name}\n"
            f"[bold]Provider / Model:[/bold] {rec.provider} / {rec.model}\n"
            f"[bold]Status:[/bold] {status} | [bold]Retries:[/bold] {rec.retry_count} | "
            f"[bold]Latency:[/bold] {rec.total_latency_ms:.1f} ms | "
            f"[bold]Tokens:[/bold] {rec.total_tokens}",
            title="Structured Extraction Result",
            border_style="cyan",
        )
    )
    if rec.success and rec.data is not None:
        console.print(Panel(rec.data.model_dump_json(indent=2), title="Validated JSON", border_style="green"))
    else:
        console.print(Panel(f"[red]{rec.error}[/red]", title="Validation Failure", border_style="red"))


def main(argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """CLI entry point returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    out = console or Console()
    _configure_logging(getattr(args, "verbose", False))

    try:
        if args.command == "schema":
            out.print(Panel(get_invoice_json_schema(), title="InvoiceData JSON Schema", border_style="cyan"))
            return 0

        if args.command == "config-check":
            cfg = load_config(provider_override=args.provider, model_override=args.model)
            table = Table(title="Active Extractor Configuration")
            table.add_column("Setting", style="bold cyan")
            table.add_column("Value")
            table.add_row("Provider", cfg.provider)
            table.add_row("Model", cfg.model)
            table.add_row("API Key", mask_secret(cfg.api_key))
            table.add_row("Base URL", cfg.base_url or "<provider default>")
            table.add_row("Temperature", str(cfg.temperature))
            table.add_row("Max Tokens", str(cfg.max_tokens))
            table.add_row("Timeout (s)", str(cfg.timeout_seconds))
            table.add_row("Transient Retries", str(cfg.max_retries))
            table.add_row("Validation Retries", str(cfg.validation_max_retries))
            out.print(table)
            return 0

        from extractor.client import LLMClient, LLMClientError

        if args.command == "extract":
            file_path = Path(args.file)
            if not file_path.is_file():
                raise FileNotFoundError(f"Input file not found: {file_path}")
            cfg = _load_config_from_args(args)
            client = LLMClient(cfg)
            rec = extract_invoice(
                document_text=file_path.read_text(encoding="utf-8"),
                document_name=file_path.name,
                config=cfg,
                client=client,
            )
            _render_single_record(rec, out)
            if rec.success and not args.no_save:
                saved = save_validated_json(rec, outputs_dir=Path(args.outputs_dir))
                if saved:
                    out.print(f"[bold green]Saved JSON:[/bold green] {saved}")
            return 0 if rec.success else 1

        if args.command == "evaluate":
            samples_dir = Path(args.samples_dir)
            sample_files = sorted(samples_dir.glob("*.txt"))
            if not sample_files:
                raise FileNotFoundError(f"No .txt sample invoices found in {samples_dir}")

            ground_truth = load_ground_truth(args.ground_truth)
            cfg = _load_config_from_args(args)
            cfg.require_api_key()
            client = LLMClient(cfg)

            records: list[ExtractionRecord] = []
            for path in sample_files:
                records.append(
                    extract_invoice(
                        document_text=path.read_text(encoding="utf-8"),
                        document_name=path.name,
                        config=cfg,
                        client=client,
                    )
                )

            accuracy = evaluate_batch(records, ground_truth)

            doc_table = Table(title="Invoice Extraction & Field Validation Results")
            doc_table.add_column("Document", style="bold cyan")
            doc_table.add_column("Schema")
            doc_table.add_column("Retries", justify="right")
            doc_table.add_column("Name")
            doc_table.add_column("Date")
            doc_table.add_column("Amount")
            doc_table.add_column("Items")
            doc_table.add_column("Tokens", justify="right")

            rec_by_name = {r.document_name: r for r in records}
            ok_tag = lambda b: "[green]PASS[/green]" if b else "[red]FAIL[/red]"
            for ev in accuracy.evaluations:
                rec = rec_by_name[ev.document_name]
                doc_table.add_row(
                    ev.document_name,
                    ok_tag(ev.schema_valid),
                    str(ev.retry_count),
                    ok_tag(ev.name_match),
                    ok_tag(ev.date_match),
                    ok_tag(ev.amount_match),
                    ok_tag(ev.items_exact_match),
                    str(rec.total_tokens),
                )
            out.print(doc_table)

            acc_table = Table(title="Field Accuracy Summary")
            acc_table.add_column("Metric", style="bold cyan")
            acc_table.add_column("Accuracy", justify="right")
            for field_name, pct in accuracy.field_accuracies.items():
                acc_table.add_row(field_name, f"{pct:.2f}%")
            acc_table.add_row("Overall (Core 4 Fields)", f"{accuracy.overall_core_accuracy_pct:.2f}%")
            acc_table.add_row("Overall (All 6 Fields)", f"{accuracy.overall_all_fields_accuracy_pct:.2f}%")
            out.print(acc_table)

            if not args.no_save:
                artifacts = save_batch_results(
                    records=records,
                    ground_truth=ground_truth,
                    accuracy=accuracy,
                    outputs_dir=Path(args.outputs_dir),
                    results_dir=Path(args.results_dir),
                )
                out.print(f"[bold green]Saved Outputs Dir:[/bold green] {artifacts.outputs_dir}")
                out.print(f"[bold green]Saved Results CSV:[/bold green] {artifacts.results_csv_path}")
                out.print(f"[bold green]Saved Accuracy CSV:[/bold green] {artifacts.accuracy_csv_path}")
                out.print(f"[bold green]Saved Report MD:[/bold green] {artifacts.report_md_path}")

            return 0 if accuracy.valid_documents == accuracy.total_documents else 1

        parser.print_help()
        return 1

    except (ConfigError, ValueError, FileNotFoundError, KeyError) as exc:
        out.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "LLMClientError":
            out.print(f"[bold red]Error:[/bold red] {exc}")
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
