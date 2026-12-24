"""Library-first PHI de-identification layer (optional Presidio + deterministic regex)."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any, Literal

RedactionBackend = Literal["presidio+regex", "regex"]

PHI_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "<EMAIL>",
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "<SSN>",
    ),
    (
        "MRN",
        re.compile(r"\b(?:MRN|Medical Record(?:\s+Number)?|Patient\s+ID)\s*[:#=-]?\s*[A-Za-z0-9-]{4,20}\b", re.IGNORECASE),
        "<MRN>",
    ),
    (
        "NAME",
        re.compile(r"\b(?:Patient\s+Name|Full\s+Name|Name)\s*:\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"),
        "<NAME>",
    ),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
        "<PHONE>",
    ),
    (
        "DATE",
        re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}-\d{1,2}-\d{4})\b"),
        "<DATE>",
    ),
    (
        "IP_ADDRESS",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "<IP>",
    ),
    (
        "ADDRESS",
        re.compile(
            r"\bAddress\s*:\s*[^,\n.;]+(?:,\s*(?!IP\b|email\b|phone\b|DOB\b|Age\b|MRN\b|SSN\b)[^,\n.;]+)?",
            re.IGNORECASE,
        ),
        "<ADDRESS>",
    ),
)


@dataclass(frozen=True)
class RedactionResult:
    """De-identified text along with category counts (never stores raw secret/PHI values)."""

    text: str
    redactions: dict[str, int] = field(default_factory=dict)
    backend: RedactionBackend = "regex"

    @property
    def total_redactions(self) -> int:
        return sum(self.redactions.values())


@functools.lru_cache(maxsize=1)
def load_presidio_engines() -> tuple[Any, Any, Any] | None:
    """Load optional Microsoft Presidio engines if installed and runnable."""
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
        from presidio_anonymizer.entities import OperatorConfig

        return AnalyzerEngine(), AnonymizerEngine(), OperatorConfig
    except Exception:
        return None


def redact_phi_text(text: str, *, use_presidio: bool = True) -> RedactionResult:
    """Scrub PHI identifiers from free text using optional Presidio + deterministic regex.

    Preserves clinical attributes (age, labs, diagnoses, medications, ECOG) while replacing
    direct identifiers with typed placeholders.
    """
    if not text:
        return RedactionResult(text=text, redactions={}, backend="regex")

    cleaned = text
    counts: dict[str, int] = {}
    backend: RedactionBackend = "regex"

    if use_presidio:
        engines = load_presidio_engines()
        if engines is not None:
            analyzer, anonymizer, operator_cfg = engines
            results = analyzer.analyze(text=cleaned, language="en")
            if results:
                operators = {
                    res.entity_type: operator_cfg("replace", {"new_value": f"<{res.entity_type}>"})
                    for res in results
                }
                cleaned = anonymizer.anonymize(
                    text=cleaned,
                    analyzer_results=results,
                    operators=operators,
                ).text
                for res in results:
                    counts[res.entity_type] = counts.get(res.entity_type, 0) + 1
            backend = "presidio+regex"

    for label, pattern, placeholder in PHI_PATTERNS:
        cleaned, num = pattern.subn(placeholder, cleaned)
        if num > 0:
            counts[label] = counts.get(label, 0) + num

    return RedactionResult(text=cleaned, redactions=counts, backend=backend)
