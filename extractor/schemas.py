"""Pydantic v2 schemas for structured invoice extraction and validation."""

from __future__ import annotations

import json
from datetime import date as dt_date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LineItem(BaseModel):
    """Single billed line item on an invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: Annotated[str, Field(min_length=1, description="Item or service description.")]
    quantity: Annotated[float, Field(gt=0, description="Units billed (must be > 0).")]
    unit_price: Annotated[float, Field(ge=0, description="Price per unit (>= 0).")]
    line_total: Annotated[float, Field(ge=0, description="Line total amount (>= 0).")]

    @field_validator("quantity", "unit_price", "line_total")
    @classmethod
    def _round_numeric(cls, value: float) -> float:
        return round(float(value), 2)

    @model_validator(mode="after")
    def _check_line_math(self) -> LineItem:
        if self.unit_price > 0 and self.line_total > 0:
            expected = round(self.quantity * self.unit_price, 2)
            if abs(expected - self.line_total) > 0.15:
                raise ValueError(
                    f"Line item '{self.description}' total ({self.line_total}) does not match "
                    f"quantity ({self.quantity}) * unit_price ({self.unit_price}) = {expected}."
                )
        return self


class InvoiceData(BaseModel):
    """Validated structured invoice fields extracted from unstructured text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    invoice_number: Annotated[
        str | None,
        Field(default=None, description="Invoice or receipt identifier if present."),
    ]
    name: Annotated[
        str,
        Field(min_length=1, description="Issuer / vendor / company name."),
    ]
    date: Annotated[
        str,
        Field(description="Invoice issue date normalized to ISO YYYY-MM-DD format."),
    ]
    currency: Annotated[
        str,
        Field(default="USD", min_length=3, max_length=3, description="3-letter ISO currency code (e.g. USD, INR, EUR, GBP)."),
    ]
    amount: Annotated[
        float,
        Field(gt=0, description="Final payable grand total amount (must be > 0)."),
    ]
    items: Annotated[
        list[LineItem],
        Field(min_length=1, description="List of extracted line items (at least one)."),
    ]

    @field_validator("date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        cleaned = value.strip()
        try:
            parsed = dt_date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Date '{value}' must be a valid ISO date in YYYY-MM-DD format."
            ) from exc
        return parsed.isoformat()

    @field_validator("currency")
    @classmethod
    def _normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(f"Currency '{value}' must be a 3-letter ISO code (e.g. USD).")
        return cleaned

    @field_validator("amount")
    @classmethod
    def _round_amount(cls, value: float) -> float:
        return round(float(value), 2)


def get_invoice_json_schema() -> str:
    """Return formatted JSON Schema for InvoiceData to embed in LLM prompts."""
    return json.dumps(InvoiceData.model_json_schema(), indent=2)
