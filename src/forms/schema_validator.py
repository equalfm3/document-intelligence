"""Schema validation for extracted form data."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class FieldConstraint(str, Enum):
    """Types of validation constraints."""

    REQUIRED = "required"
    OPTIONAL = "optional"
    PATTERN = "pattern"
    MIN_LENGTH = "min_length"
    MAX_LENGTH = "max_length"
    ENUM = "enum"
    NUMERIC_RANGE = "numeric_range"


@dataclass
class FieldSchema:
    """Schema definition for a single form field."""

    name: str
    display_name: str
    data_type: str = "string"  # string, number, date, boolean
    required: bool = True
    pattern: Optional[str] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    allowed_values: Optional[list[str]] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    aliases: list[str] = field(default_factory=list)


@dataclass
class FormSchema:
    """Schema definition for a complete form type."""

    form_type: str
    version: str
    fields: list[FieldSchema] = field(default_factory=list)

    def get_field(self, name: str) -> Optional[FieldSchema]:
        """Look up a field by name or alias."""
        name_lower = name.lower().strip().rstrip(":")
        for fld in self.fields:
            if fld.name.lower() == name_lower:
                return fld
            if fld.display_name.lower() == name_lower:
                return fld
            if any(a.lower() == name_lower for a in fld.aliases):
                return fld
        return None


@dataclass
class ValidationError:
    """A single validation error."""

    field_name: str
    error_type: str
    message: str
    value: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of schema validation."""

    is_valid: bool
    errors: list[ValidationError] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    matched_fields: int = 0
    total_schema_fields: int = 0
    coverage: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "is_valid": self.is_valid,
            "matched_fields": self.matched_fields,
            "total_schema_fields": self.total_schema_fields,
            "coverage": round(self.coverage, 4),
            "errors": [
                {
                    "field": e.field_name,
                    "type": e.error_type,
                    "message": e.message,
                    "value": e.value,
                }
                for e in self.errors
            ],
            "warnings": self.warnings,
        }


class SchemaValidator:
    """Validate extracted form data against a schema."""

    def __init__(self, strict_mode: bool = False, fuzzy_match_threshold: float = 0.7) -> None:
        self.strict_mode = strict_mode
        self.fuzzy_match_threshold = fuzzy_match_threshold

    def validate(self, extracted_pairs: dict[str, str], schema: FormSchema) -> ValidationResult:
        """Validate extracted key-value pairs against a form schema."""
        errors: list[ValidationError] = []
        warnings: list[str] = []
        matched = 0

        normalized = {k.lower().strip().rstrip(":"): v for k, v in extracted_pairs.items()}

        for field_schema in schema.fields:
            value = self._find_field_value(field_schema, normalized)

            if value is None:
                if field_schema.required:
                    errors.append(ValidationError(
                        field_name=field_schema.name,
                        error_type="missing_required",
                        message=f"Required field '{field_schema.display_name}' not found",
                    ))
                else:
                    warnings.append(f"Optional field '{field_schema.display_name}' not found")
                continue

            matched += 1
            field_errors = self._validate_field(field_schema, value)
            errors.extend(field_errors)

        unmatched_keys = set(normalized.keys()) - {
            f.name.lower() for f in schema.fields
        } - {
            alias.lower() for f in schema.fields for alias in f.aliases
        } - {
            f.display_name.lower() for f in schema.fields
        }
        if unmatched_keys:
            warnings.append(f"Unrecognized fields: {', '.join(sorted(unmatched_keys))}")

        total = len(schema.fields)
        coverage = matched / max(total, 1)

        if self.strict_mode:
            is_valid = len(errors) == 0
        else:
            is_valid = not any(e.error_type == "missing_required" for e in errors)

        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            matched_fields=matched,
            total_schema_fields=total,
            coverage=coverage,
        )

    def _find_field_value(
        self, field_schema: FieldSchema, normalized: dict[str, str]
    ) -> Optional[str]:
        """Find the value for a schema field in extracted data."""
        candidates = [field_schema.name.lower()] + [
            a.lower() for a in field_schema.aliases
        ] + [field_schema.display_name.lower()]

        for candidate in candidates:
            if candidate in normalized:
                return normalized[candidate]

        for key in normalized:
            similarity = self._string_similarity(key, field_schema.name.lower())
            if similarity >= self.fuzzy_match_threshold:
                return normalized[key]
        return None

    def _validate_field(self, field_schema: FieldSchema, value: str) -> list[ValidationError]:
        """Validate a single field value against its schema."""
        errors: list[ValidationError] = []
        if field_schema.data_type == "number":
            try:
                num_val = float(value.replace(",", "").replace("$", "").strip())
                if field_schema.min_value is not None and num_val < field_schema.min_value:
                    errors.append(ValidationError(field_schema.name, "below_minimum", f"Value {num_val} below min {field_schema.min_value}", value))
                if field_schema.max_value is not None and num_val > field_schema.max_value:
                    errors.append(ValidationError(field_schema.name, "above_maximum", f"Value {num_val} above max {field_schema.max_value}", value))
            except ValueError:
                errors.append(ValidationError(field_schema.name, "invalid_type", f"Expected number, got '{value}'", value))
        if field_schema.pattern and not re.match(field_schema.pattern, value):
            errors.append(ValidationError(field_schema.name, "pattern_mismatch", f"Value doesn't match pattern '{field_schema.pattern}'", value))
        if field_schema.min_length and len(value) < field_schema.min_length:
            errors.append(ValidationError(field_schema.name, "too_short", f"Length {len(value)} below min {field_schema.min_length}", value))
        if field_schema.max_length and len(value) > field_schema.max_length:
            errors.append(ValidationError(field_schema.name, "too_long", f"Length {len(value)} above max {field_schema.max_length}", value))
        if field_schema.allowed_values and value.lower() not in [v.lower() for v in field_schema.allowed_values]:
            errors.append(ValidationError(field_schema.name, "invalid_value", f"Value '{value}' not in allowed values", value))

        return errors

    @staticmethod
    def _string_similarity(a: str, b: str) -> float:
        """Compute normalized Levenshtein similarity between two strings."""
        if a == b:
            return 1.0
        len_a, len_b = len(a), len(b)
        if len_a == 0 or len_b == 0:
            return 0.0
        matrix = [[0] * (len_b + 1) for _ in range(len_a + 1)]
        for i in range(len_a + 1):
            matrix[i][0] = i
        for j in range(len_b + 1):
            matrix[0][j] = j
        for i in range(1, len_a + 1):
            for j in range(1, len_b + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                matrix[i][j] = min(
                    matrix[i - 1][j] + 1,
                    matrix[i][j - 1] + 1,
                    matrix[i - 1][j - 1] + cost,
                )
        distance = matrix[len_a][len_b]
        return 1.0 - distance / max(len_a, len_b)


def build_invoice_schema() -> FormSchema:
    """Build a sample invoice form schema."""
    return FormSchema(
        form_type="invoice",
        version="1.0",
        fields=[
            FieldSchema(name="invoice_number", display_name="Invoice Number",
                        required=True, pattern=r"^[A-Z0-9\-]+$",
                        aliases=["invoice no", "inv #", "invoice #"]),
            FieldSchema(name="date", display_name="Date",
                        data_type="date", required=True,
                        pattern=r"\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}",
                        aliases=["invoice date", "issue date"]),
            FieldSchema(name="total", display_name="Total Amount",
                        data_type="number", required=True,
                        min_value=0.0, aliases=["total", "amount due", "grand total"]),
            FieldSchema(name="vendor_name", display_name="Vendor Name",
                        required=True, aliases=["from", "seller", "company"]),
            FieldSchema(name="customer_name", display_name="Customer Name",
                        required=False, aliases=["to", "buyer", "bill to"]),
        ],
    )


def main() -> None:
    """CLI entrypoint for schema validation."""
    parser = argparse.ArgumentParser(description="Validate extracted form data")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--schema", type=str, default="invoice")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    with open(args.input) as f:
        data = json.load(f)
    pairs = {p["key"]["text"]: p["value"]["text"] for p in data.get("pairs", [])}
    schema = build_invoice_schema()
    validator = SchemaValidator()
    result = validator.validate(pairs, schema)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
    else:
        print(json.dumps(result.to_dict(), indent=2))
    print(f"Form {'VALID' if result.is_valid else 'INVALID'} — {result.matched_fields}/{result.total_schema_fields} fields")


if __name__ == "__main__":
    main()
