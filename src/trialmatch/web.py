"""Minimal FastAPI glass-box demo UI for TrialMatch (live or offline, durable HITL)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from evals.run_eval import VIGNETTES_PATH, deterministic_eval_caller
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from trialmatch.config import get_settings
from trialmatch.gateway import LLMGateway
from trialmatch.mcp_server import fetch_trials
from trialmatch.memory import open_checkpointer
from trialmatch.models import AuditTrace, PatientProfile, SourceManifest, TrialFit, TrialRecord
from trialmatch.privacy import redact_phi_text
from trialmatch.workflow import build_hitl_review_graph, run_matching_pipeline

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"
CACHED_RESULTS_PATH = Path(__file__).resolve().parents[2] / "evals" / "vignettes" / "cached_results.json"
DEFAULT_DB = os.getenv("CHECKPOINT_DB", "data/trialmatch_hitl.db")

# In-process registry mapping active thread_id -> (patient, trials, offline_mode) for resume calls.
PENDING_CONTEXTS: dict[str, tuple[PatientProfile, list[TrialRecord], bool]] = {}


class MatchRequest(BaseModel):
    patient: PatientProfile
    offline_demo: bool = True
    max_trials: int = Field(default=3, ge=1, le=20)
    custom_trials: list[TrialRecord] = Field(default_factory=list)


class HitlResumeRequest(BaseModel):
    thread_id: str
    approved: bool = True
    note: str = ""


def load_presets() -> list[dict[str, Any]]:
    if not VIGNETTES_PATH.exists():
        return []
    raw = json.loads(VIGNETTES_PATH.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else []


def load_cached_results() -> dict[str, dict[str, Any]]:
    if not CACHED_RESULTS_PATH.exists():
        return {}
    raw = json.loads(CACHED_RESULTS_PATH.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def create_app(checkpoint_db: str | None = None) -> FastAPI:
    """Create the TrialMatch FastAPI application."""
    app = FastAPI(title="TrialMatch", version="2.0.0")
    db_path = (checkpoint_db if checkpoint_db is not None else DEFAULT_DB).strip() or None

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(
            TEMPLATE_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg = get_settings()
        return {
            "status": "ok",
            "app": "TrialMatch",
            "llm_provider": cfg.llm_provider,
            "fast_model": cfg.fast_model,
            "reasoning_model": cfg.reasoning_model,
            "llm_privacy_mode": cfg.llm_privacy_mode,
            "ollama_think": cfg.ollama_think,
            "checkpoint_db": db_path or "memory",
        }

    @app.get("/api/presets")
    async def presets() -> list[dict[str, Any]]:
        return load_presets()

    @app.post("/api/match")
    async def match(req: MatchRequest) -> dict[str, Any]:
        cfg = get_settings().model_copy(update={"max_trials_to_judge": req.max_trials})
        redaction = redact_phi_text(req.patient.clinical_note, use_presidio=False)

        if req.offline_demo:
            if not req.custom_trials:
                cached = load_cached_results().get(req.patient.primary_condition)
                if cached is not None:
                    return {**cached, "phi_redactions": {"backend": redaction.backend, "counts": redaction.redactions}}
            gw = LLMGateway(
                settings=cfg.model_copy(update={"llm_provider": "ollama"}),
                caller=deterministic_eval_caller(),
            )
            trials = req.custom_trials
            manifests: list[SourceManifest] = []
            if not trials:
                for p in load_presets():
                    if p.get("patient", {}).get("primary_condition") == req.patient.primary_condition:
                        trials = [TrialRecord.model_validate(t) for t in p.get("trials", [])]
                        break
            if not trials:
                preset_fallback = load_presets()
                if preset_fallback:
                    trials = [TrialRecord.model_validate(t) for t in preset_fallback[0].get("trials", [])]
        else:
            gw = LLMGateway(settings=cfg)
            if req.custom_trials:
                trials, manifests = req.custom_trials, []
            else:
                trials, manifest = await fetch_trials(
                    req.patient.primary_condition, page_size=20, max_pages=2
                )
                manifests = [manifest]

        reader_md, trace, fits = await run_matching_pipeline(
            req.patient, trials, gw, settings=cfg, manifests=manifests
        )

        missing_items = list(
            dict.fromkeys(item for fit in fits for item in fit.missing_information if item.strip())
        )
        hitl_interrupt: dict[str, Any] | None = None
        if missing_items:
            if db_path:
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            async with open_checkpointer(db_path) as cp:
                graph = build_hitl_review_graph(
                    checkpointer=cp, patient=req.patient, trials=trials, gateway=gw
                )
                paused = await graph.ainvoke(
                    {
                        "patient_id": req.patient.patient_id,
                        "missing_items": missing_items,
                        "clinician_response": None,
                        "status": "pending",
                        "reader_md": reader_md,
                        "audit_trace": trace.model_dump(mode="json"),
                        "fits": [f.model_dump(mode="json") for f in fits],
                    },
                    config={"configurable": {"thread_id": trace.run_id}},
                    version="v2",
                )
                if paused.interrupts:
                    hitl_interrupt = dict(paused.interrupts[0].value)
                    PENDING_CONTEXTS[trace.run_id] = (req.patient, trials, req.offline_demo)

        return {
            "thread_id": trace.run_id,
            "mode": "offline_demo" if req.offline_demo else f"{cfg.llm_provider}:{cfg.reasoning_model}",
            "phi_redactions": {"backend": redaction.backend, "counts": redaction.redactions},
            "reader_md": reader_md,
            "audit_trace": trace.model_dump(mode="json"),
            "fits": [f.model_dump(mode="json") for f in fits],
            "hitl_interrupt": hitl_interrupt,
        }

    @app.post("/api/hitl/resume")
    async def hitl_resume(req: HitlResumeRequest) -> dict[str, Any]:
        ctx = PENDING_CONTEXTS.get(req.thread_id)
        if ctx is None:
            raise HTTPException(status_code=404, detail="Unknown or expired HITL thread_id.")
        patient, trials, offline_demo = ctx
        cfg = get_settings()
        gw = (
            LLMGateway(
                settings=cfg.model_copy(update={"llm_provider": "ollama"}),
                caller=deterministic_eval_caller(),
            )
            if offline_demo
            else LLMGateway(settings=cfg)
        )
        async with open_checkpointer(db_path) as cp:
            graph = build_hitl_review_graph(
                checkpointer=cp, patient=patient, trials=trials, gateway=gw
            )
            resumed = await graph.ainvoke(
                Command(resume={"approved": req.approved, "note": req.note}),
                config={"configurable": {"thread_id": req.thread_id}},
                version="v2",
            )
        state = resumed.value
        trace = AuditTrace.model_validate(state["audit_trace"])
        fits = [TrialFit.model_validate(f) for f in state["fits"]]
        trace.warnings.append(
            f"hitl_review:{state['status']}:approved={req.approved}"
            + (f":note={req.note}" if req.note.strip() else "")
        )
        PENDING_CONTEXTS.pop(req.thread_id, None)
        return {
            "thread_id": req.thread_id,
            "status": state["status"],
            "reader_md": state.get("reader_md", ""),
            "audit_trace": trace.model_dump(mode="json"),
            "fits": [f.model_dump(mode="json") for f in fits],
        }

    return app


app = create_app()
