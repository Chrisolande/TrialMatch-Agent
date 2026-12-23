"""Real OpenTelemetry tracing with graceful Loguru fallback (no fake perf_counter-only logs)."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from loguru import logger

_CONFIGURED = False


def configure_telemetry(endpoint: str | None = None, service_name: str = "trialmatch-v2") -> bool:
    """Initialize OTLP gRPC TracerProvider when an endpoint is set. Returns True if enabled."""
    global _CONFIGURED
    target = (endpoint if endpoint is not None else os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")).strip()
    if not target or _CONFIGURED:
        return _CONFIGURED
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        exporter = OTLPSpanExporter(endpoint=target, insecure=target.startswith("http://"))
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _CONFIGURED = True
        return True
    except Exception as exc:
        logger.warning("OTel setup skipped; using structured logs only: {}", exc)
        return False


@contextmanager
def trace_span(name: str, **attrs: Any) -> Iterator[None]:
    """Emit an OpenTelemetry span (when configured) and structured latency metadata."""
    started = time.perf_counter()
    otel_cm: Any = None
    try:
        from opentelemetry import trace

        otel_cm = trace.get_tracer(__name__).start_as_current_span(name)
        span = otel_cm.__enter__()
        for key, value in attrs.items():
            if value is not None:
                span.set_attribute(key, str(value))
    except Exception:
        otel_cm = None

    try:
        yield
    except Exception as exc:
        if otel_cm is not None:
            otel_cm.__exit__(type(exc), exc, exc.__traceback__)
        logger.warning("span.error name={} duration_ms={:.2f}", name, (time.perf_counter() - started) * 1000)
        raise

    if otel_cm is not None:
        otel_cm.__exit__(None, None, None)
    logger.debug("span.finish name={} duration_ms={:.2f}", name, (time.perf_counter() - started) * 1000)
