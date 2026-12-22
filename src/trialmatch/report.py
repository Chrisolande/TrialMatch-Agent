"""Dual-output Jinja2 report composer & leakage validator (From Prompts to Contracts, 2607.08028)."""

from __future__ import annotations

import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from trialmatch.models import AuditTrace, PatientProfile, TrialFit

_ENV = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent / "templates"),
    autoescape=select_autoescape(enabled_extensions=("html", "htm", "xml"), default=False),
)
_REPORT_TMPL = _ENV.get_template("report.md.j2")

_FORBIDDEN_INTERNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bclaim_id\b", re.IGNORECASE),
    re.compile(r"\bcontent_sha256\b", re.IGNORECASE),
    re.compile(r"\bfallback_used\b", re.IGNORECASE),
    re.compile(r"\bprefilter_dropped\b", re.IGNORECASE),
    re.compile(r"\bslot_tokens\b", re.IGNORECASE),
    re.compile(r"\bNCT\d+:c\d+\b"),
)


def assert_no_internal_leakage(reader_report: str) -> None:
    """Enforce strict separation between reader-facing text and internal audit artifacts."""
    for pattern in _FORBIDDEN_INTERNAL_PATTERNS:
        if pattern.search(reader_report):
            raise ValueError(
                f"Reader-facing report leaked internal audit token matching {pattern.pattern!r}."
            )


def build_dual_report(
    patient: PatientProfile,
    fits: list[TrialFit],
    audit_trace: AuditTrace,
) -> tuple[str, AuditTrace]:
    """Emit (reader_facing_markdown, separate_audit_trace) with zero internal leakage."""
    reader_report = _REPORT_TMPL.render(patient=patient, fits=fits).strip()
    assert_no_internal_leakage(reader_report)
    return reader_report, audit_trace
