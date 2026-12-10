"""Example custom TaskSpec plugin adding domain-specific numeric & date validation."""
from __future__ import annotations

import re

from rightsize_llm.task import TaskSample, TaskSpec, ValidationResult

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReceiptTaskSpec(TaskSpec):
    """Extends default YAML JSON checks with positive-total and ISO-date verification."""

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        if not base.ok or not isinstance(base.parsed_json, dict):
            return base

        errors = list(base.errors)
        obj = base.parsed_json
        try:
            total = float(obj.get("total", -1))
            if total <= 0:
                errors.append("total_must_be_positive")
        except (TypeError, ValueError):
            errors.append("total_not_numeric")

        if not _DATE_RE.match(str(obj.get("date", ""))):
            errors.append("invalid_iso_date")

        return ValidationResult(ok=len(errors) == 0, errors=errors, parsed_json=obj)
