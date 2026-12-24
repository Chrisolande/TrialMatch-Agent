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
from langgraph.types import Command
from loguru import logger
from rich.console import Console

from trialmatch.config import get_settings
from trialmatch.gateway import LLMGateway
from trialmatch.kaggle_runner import KaggleRunner
from trialmatch.mcp_server import fetch_trials, mcp
from trialmatch.memory import open_checkpointer
from trialmatch.models import AuditTrace, PatientProfile, TrialFit, TrialRecord
from trialmatch.workflow import build_hitl_review_graph, run_matching_pipeline

app = typer.Typer(help="TrialMatch v2 — paper-grounded clinical trial matching harness")
kaggle_app = typer.Typer(help="Manage Kaggle GPU kernel & free Ollama inference")
app.add_typer(kaggle_app, name="kaggle")
console = Console()

METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
}


def configure_logging() -> None:
    """Configure Loguru with diagnose=False so secrets/PHI never leak in tracebacks."""
    level = get_settings().log_level.upper()
    logger.remove()
    logger.add(sys.stderr, level=level, backtrace=True, diagnose=False)


def is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip in METADATA_IPS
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
            if is_blocked_ip(resolved):
                raise typer.BadParameter(
                    "Webhook URL resolves to a local or private address."
                ) from None
        return
    if is_blocked_ip(literal_ip):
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
    max_trials: int = typer.Option(10, "--max-trials", help="Max candidate trials to judge"),
    hitl: bool = typer.Option(
        False,
        "--hitl",
        help="Pause with LangGraph HITL interrupt() when trials report missing information",
    ),
    checkpoint_db: str | None = typer.Option(
        None,
        "--checkpoint-db",
        help="Optional SQLite path or Postgres DSN for durable LangGraph HITL checkpoints",
    ),
) -> None:
    """Run matching pipeline for a patient profile JSON."""
    configure_logging()
    settings = get_settings().model_copy(update={"max_trials_to_judge": max_trials})
    patient = PatientProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    gw = LLMGateway(settings=settings)
    dsn = (checkpoint_db or settings.checkpoint_db).strip() or None

    async def run_async_step() -> tuple[str, AuditTrace, list[TrialFit], list[TrialRecord]]:
        trials, manifest = await fetch_trials(
            patient.primary_condition, page_size=20, max_pages=2
        )
        md, tr, fs = await run_matching_pipeline(
            patient, trials, gw, settings=settings, manifests=[manifest]
        )
        return md, tr, fs, trials

    reader_md, trace, fits, fetched_trials = asyncio.run(run_async_step())
    console.print(reader_md)

    if hitl:
        missing_items = list(
            dict.fromkeys(item for fit in fits for item in fit.missing_information if item.strip())
        )
        if missing_items:

            async def run_hitl_flow() -> tuple[str, AuditTrace, list[TrialFit]]:
                async with open_checkpointer(dsn) as checkpointer:
                    graph = build_hitl_review_graph(
                        checkpointer=checkpointer,
                        patient=patient,
                        trials=fetched_trials,
                        gateway=gw,
                    )
                    cfg = {"configurable": {"thread_id": trace.run_id}}
                    paused = await graph.ainvoke(
                        {
                            "patient_id": patient.patient_id,
                            "missing_items": missing_items,
                            "clinician_response": None,
                            "status": "pending",
                            "reader_md": reader_md,
                            "audit_trace": trace.model_dump(mode="json"),
                            "fits": [f.model_dump(mode="json") for f in fits],
                        },
                        config=cfg,
                        version="v2",
                    )
                    if not paused.interrupts:
                        return reader_md, trace, fits
                    console.print(
                        "\n[bold yellow]HITL review required — missing information:[/bold yellow]"
                    )
                    for item in missing_items:
                        console.print(f"- {item}")
                    approved = typer.confirm("Approve proceeding with uncertainty?", default=True)
                    note = typer.prompt("Clinician note / missing values (optional)", default="")
                    resumed = await graph.ainvoke(
                        Command(resume={"approved": approved, "note": note}),
                        config=cfg,
                        version="v2",
                    )
                    state = resumed.value
                    status = state["status"]
                    out_trace = (
                        AuditTrace.model_validate(state["audit_trace"])
                        if state.get("audit_trace")
                        else trace
                    )
                    out_fits = (
                        [TrialFit.model_validate(f) for f in state["fits"]]
                        if state.get("fits")
                        else fits
                    )
                    out_trace.warnings.append(
                        f"hitl_review:{status}:approved={approved}"
                        + (f":note={note}" if note else "")
                    )
                    console.print(f"HITL review recorded: status={status}, approved={approved}")
                    out_md = state.get("reader_md") or reader_md
                    if status == "rescored" and out_md:
                        console.print(
                            "\n[bold green]Updated report after LangGraph HITL re-scoring:[/bold green]"
                        )
                        console.print(out_md)
                    return out_md, out_trace, out_fits

            reader_md, trace, fits = asyncio.run(run_hitl_flow())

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


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for the Web UI"),
    port: int = typer.Option(8000, "--port", help="Bind port for the Web UI"),
) -> None:
    """Launch the TrialMatch FastAPI glass-box interactive Web UI."""
    import uvicorn

    configure_logging()
    uvicorn.run("trialmatch.web:app", host=host, port=port, reload=False)


@kaggle_app.command("status")
def kaggle_status_cmd() -> None:
    """Show active Kaggle kernel ID, redacted proxy URL, GPU info, and Ollama models."""
    configure_logging()

    async def run_async_step() -> dict[str, Any]:
        runner = KaggleRunner()
        kernel_id = await runner.get_kernel_id()
        gpu_info = await runner.check_gpu_status()
        return {"proxy_url": runner.redacted_proxy_url, "kernel_id": kernel_id, **gpu_info}

    info = asyncio.run(run_async_step())
    console.print_json(data=info)


@kaggle_app.command("setup-ollama")
def kaggle_setup_ollama_cmd(
    model: str = typer.Option("qwen2.5:7b", "--model", help="Ollama model tag to pull on Kaggle GPU"),
) -> None:
    """Install/start Ollama inside the Kaggle GPU kernel and pull an open-source model."""
    configure_logging()
    info = asyncio.run(KaggleRunner().bootstrap_ollama(model=model))
    console.print_json(data=info)


@kaggle_app.command("exec")
def kaggle_exec_cmd(
    code: str = typer.Argument(..., help="Python snippet to execute in the remote Kaggle kernel"),
) -> None:
    """Execute Python remotely inside the Kaggle GPU kernel over Jupyter WebSocket."""
    configure_logging()
    result = asyncio.run(KaggleRunner().execute_code(code))
    if result.stdout:
        console.print(result.stdout, end="")
    if result.stderr:
        typer.echo(result.stderr, err=True, nl=False)
    if not result.ok:
        typer.echo(f"Remote error: {result.error}", err=True)
        raise typer.Exit(code=1)


@kaggle_app.command("push")
def kaggle_push_cmd(
    local_path: Path = typer.Argument(..., help="Local file path to upload"),
    remote_path: str = typer.Argument(..., help="Destination path in Kaggle workspace"),
) -> None:
    """Upload a local file to the Kaggle kernel via Jupyter Contents API."""
    configure_logging()
    asyncio.run(KaggleRunner().push_file(local_path, remote_path))
    console.print(f"Uploaded {local_path} -> {remote_path}")


@kaggle_app.command("pull")
def kaggle_pull_cmd(
    remote_path: str = typer.Argument(..., help="Source path in Kaggle workspace"),
    local_path: Path = typer.Argument(..., help="Local destination file path"),
) -> None:
    """Download a file from the Kaggle kernel via Jupyter Contents API."""
    configure_logging()
    out = asyncio.run(KaggleRunner().pull_file(remote_path, local_path))
    console.print(f"Downloaded {remote_path} -> {out}")


if __name__ == "__main__":
    app()
