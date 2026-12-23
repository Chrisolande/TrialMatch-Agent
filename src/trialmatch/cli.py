"""Typer CLI with DNS-validated SSRF-safe webhooks and secret-safe Loguru config."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import typer
from loguru import logger
from rich.console import Console

from trialmatch.config import get_settings
from trialmatch.gateway import LLMGateway
from trialmatch.mcp_server import fetch_trials, mcp
from trialmatch.models import PatientProfile, TrialFit
from trialmatch.workflow import run_matching_pipeline

app = typer.Typer(help="TrialMatch v2 — paper-grounded clinical trial matching harness")
console = Console()

_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
}


def configure_logging() -> None:
    """Configure Loguru with diagnose=False so secrets/PHI never leak in tracebacks."""
    level = get_settings().log_level.upper()
    logger.remove()
    logger.add(sys.stderr, level=level, backtrace=True, diagnose=False)


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip in _METADATA_IPS
    )


def validate_webhook_url(url: str, *, allow_local: bool = False) -> None:
    """Reject non-HTTPS, embedded credentials, allowlist misses, and DNS-resolved private IPs."""
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        raise typer.BadParameter("Webhook URL must not contain embedded credentials.")
    if not parsed.hostname:
        raise typer.BadParameter("Webhook URL must include a hostname.")
    if parsed.scheme != "https" and not (allow_local and parsed.scheme == "http"):
        raise typer.BadParameter("Webhook URL must use HTTPS.")

    allowed_raw = get_settings().webhook_allowed_hosts
    allowed = {h.strip().lower() for h in allowed_raw.split(",") if h.strip()}
    if allowed and parsed.hostname.lower() not in allowed:
        raise typer.BadParameter("Webhook host is not in WEBHOOK_ALLOWED_HOSTS.")

    if allow_local:
        return

    host = parsed.hostname.strip("[]").lower()
    if host == "localhost":
        raise typer.BadParameter("Webhook URL targets a local or private address.")
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return
        for info in infos:
            try:
                resolved = ipaddress.ip_address(info[4][0])
            except ValueError:
                continue
            if _is_blocked_ip(resolved):
                raise typer.BadParameter(
                    "Webhook URL resolves to a local or private address."
                ) from None
        return
    if _is_blocked_ip(literal_ip):
        raise typer.BadParameter("Webhook URL targets a local or private address.")


def build_webhook_payload(run_id: str, fits: list[TrialFit]) -> tuple[bytes, dict[str, str]]:
    """Build metadata-only webhook body (zero report_text / PHI) with optional HMAC signature."""
    counts: dict[str, int] = {}
    for fit in fits:
        counts[fit.category] = counts.get(fit.category, 0) + 1
    body = json.dumps(
        {"run_id": run_id, "total_evaluated": len(fits), "category_counts": counts},
        separators=(",", ":"),
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    secret = get_settings().webhook_signing_secret.get_secret_value().strip()
    if secret:
        sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-TrialMatch-Signature"] = f"sha256={sig}"
    return body, headers


@app.command("match")
def match_cmd(
    profile_path: Path = typer.Argument(..., help="Path to patient profile JSON"),
    audit_out: Path | None = typer.Option(None, "--audit-out", help="Optional AuditTrace JSON path"),
    webhook_url: str | None = typer.Option(None, "--webhook-url", help="Optional HTTPS webhook"),
) -> None:
    """Run matching pipeline for a patient profile JSON."""
    configure_logging()
    patient = PatientProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))

    async def _run() -> tuple[str, Any, list[TrialFit]]:
        trials, _ = await fetch_trials(patient.primary_condition)
        return await run_matching_pipeline(patient, trials, LLMGateway())

    reader_md, trace, fits = asyncio.run(_run())
    console.print(reader_md)
    if audit_out:
        audit_out.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    if webhook_url:
        validate_webhook_url(webhook_url)
        body, headers = build_webhook_payload(trace.run_id, fits)
        httpx.post(webhook_url, content=body, headers=headers, timeout=15.0).raise_for_status()


@app.command("mcp-serve")
def mcp_serve_cmd() -> None:
    """Start the FastMCP server over stdio transport."""
    configure_logging()
    mcp.run()


if __name__ == "__main__":
    app()
