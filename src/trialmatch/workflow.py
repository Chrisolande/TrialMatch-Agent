"""LLM-as-Code concurrent batch pipeline (2606.15874) + LangGraph HITL interrupt loop."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from trialmatch.config import Settings, get_settings
from trialmatch.criteria import NotEnoughInformationError, parse_trial_criteria_quarantined
from trialmatch.gateway import LLMGateway
from trialmatch.judge import evaluate_trial, rank_trial_fits
from trialmatch.memory import PatientMemoryStore, PolicyPlaybook
from trialmatch.models import (
    AuditTrace,
    ExecutionEvent,
    PatientProfile,
    SourceManifest,
    TrialFit,
    TrialRecord,
    VersionStamp,
)
from trialmatch.report import build_dual_report
from trialmatch.retrieval import build_ollama_embedder, hybrid_retrieve, prefilter_trials


async def _evaluate_single_branch(
    patient: PatientProfile,
    trial: TrialRecord,
    gateway: LLMGateway,
    policy_text: str,
) -> tuple[TrialFit, int, bool, str | None, dict[str, int], list[ExecutionEvent]]:
    """Isolated DAG frame (O(depth)): parse via CaMeL Q-LLM, then judge 1 trial."""
    branch_tokens: dict[str, int] = {}
    events: list[ExecutionEvent] = []
    try:
        parsed = await parse_trial_criteria_quarantined(trial, gateway)
        events.append(ExecutionEvent(node_name=f"parse:{trial.nct_id}", success=True))
    except NotEnoughInformationError as exc:
        events.append(
            ExecutionEvent(
                node_name=f"parse:{trial.nct_id}",
                success=False,
                recovered=True,
                error_type="NotEnoughInformationError",
            )
        )
        return (
            TrialFit(
                nct_id=trial.nct_id,
                title=trial.title,
                fit_score=0,
                confidence=0.0,
                missing_information=["Eligibility criteria could not be parsed cleanly."],
                rationale="Insufficient structured criteria available for automated review.",
            ),
            0,
            True,
            str(exc),
            branch_tokens,
            events,
        )
    fit, downgraded, fallback = await evaluate_trial(
        patient,
        trial,
        parsed,
        gateway,
        policy_text=policy_text,
        slot_tokens_out=branch_tokens,
    )
    events.append(
        ExecutionEvent(
            node_name=f"judge:{trial.nct_id}",
            success=not fallback,
            recovered=fallback,
            error_type="JudgeFallback" if fallback else None,
        )
    )
    return fit, downgraded, fallback, None, branch_tokens, events


async def run_matching_pipeline(
    patient: PatientProfile,
    corpus: list[TrialRecord],
    gateway: LLMGateway,
    *,
    playbook: PolicyPlaybook | None = None,
    settings: Settings | None = None,
    run_id: str | None = None,
    manifests: list[SourceManifest] | None = None,
) -> tuple[str, AuditTrace, list[TrialFit]]:
    """Code-owned async workflow: retrieve -> prefilter -> gather(trial) -> rank -> dual report."""
    cfg = settings or get_settings()
    active_run_id = run_id or uuid.uuid4().hex[:12]
    policy_text = playbook.render_for_prompt(exclude_case_id=patient.patient_id) if playbook else ""
    embedder = build_ollama_embedder(cfg)

    candidates = hybrid_retrieve(
        patient,
        corpus,
        top_k=cfg.max_trials_to_judge,
        threshold=cfg.hybrid_retrieval_threshold,
        embedder=embedder,
    )
    kept, dropped = prefilter_trials(patient, candidates)

    branches = await asyncio.gather(
        *[_evaluate_single_branch(patient, trial, gateway, policy_text) for trial in kept]
    )

    fits: list[TrialFit] = []
    total_downgraded = 0
    any_fallback = False
    warnings: list[str] = []
    claims_admitted = 0
    total_slot_tokens: dict[str, int] = {}
    all_events: list[ExecutionEvent] = []

    for fit, downgraded, fallback, warn, branch_tokens, branch_events in branches:
        fits.append(fit)
        total_downgraded += downgraded
        any_fallback = any_fallback or fallback
        claims_admitted += len(fit.claims)
        all_events.extend(branch_events)
        for slot, count in branch_tokens.items():
            total_slot_tokens[slot] = total_slot_tokens.get(slot, 0) + count
        if warn:
            warnings.append(warn)

    ranked = rank_trial_fits(fits)
    trace = AuditTrace(
        run_id=active_run_id,
        version=VersionStamp(
            code_version=cfg.code_version,
            prompt_version=cfg.prompt_version,
            model=cfg.reasoning_model,
            policy_version=playbook.version if playbook else "none",
            corpus_snapshot=cfg.corpus_snapshot,
        ),
        manifests=list(manifests or []),
        prefilter_dropped=dropped,
        slot_tokens=total_slot_tokens,
        events=all_events,
        claims_admitted=claims_admitted,
        claims_downgraded_unverified=total_downgraded,
        fallback_used=any_fallback,
        warnings=warnings,
    )
    reader_md, final_trace = build_dual_report(patient, ranked, trace)
    return reader_md, final_trace, ranked


class ReviewState(TypedDict, total=False):
    patient_id: str
    missing_items: list[str]
    clinician_response: dict[str, Any] | None
    status: str
    reader_md: str
    audit_trace: dict[str, Any] | None
    fits: list[dict[str, Any]]


def build_hitl_review_graph(
    checkpointer: Any | None = None,
    *,
    patient: PatientProfile | None = None,
    trials: list[TrialRecord] | None = None,
    gateway: LLMGateway | None = None,
    playbook: PolicyPlaybook | None = None,
    memory_store: PatientMemoryStore | None = None,
) -> Any:
    """Native 2-node LangGraph HITL workflow: interrupt() -> Command(goto='rescore'|END)."""
    can_rescore = patient is not None and trials is not None and gateway is not None

    def review_node(state: ReviewState) -> Command[Literal["rescore", "__end__"]]:
        if not state.get("missing_items"):
            return Command(
                update={"status": "approved", "clinician_response": None}, goto="__end__"
            )
        response = interrupt(
            {
                "patient_id": state["patient_id"],
                "missing_items": state["missing_items"],
                "prompt": "Provide missing clinical details or approve proceeding with uncertainty.",
            }
        )
        approved = isinstance(response, dict) and bool(response.get("approved"))
        note = str(response.get("note", "")).strip() if isinstance(response, dict) else ""
        target: Literal["rescore", "__end__"] = (
            "rescore" if (can_rescore and approved and note) else "__end__"
        )
        return Command(update={"clinician_response": response, "status": "reviewed"}, goto=target)

    async def rescore_node(state: ReviewState) -> dict[str, Any]:
        if patient is None or trials is None or gateway is None:
            return {"status": "reviewed"}
        resp = state.get("clinician_response") or {}
        note = str(resp.get("note", "")).strip()
        raw_trace = state.get("audit_trace")
        if raw_trace is None:
            return {"status": "reviewed"}
        prior_trace = (
            raw_trace
            if isinstance(raw_trace, AuditTrace)
            else AuditTrace.model_validate(raw_trace)
        )
        prior_fits = [
            f if isinstance(f, TrialFit) else TrialFit.model_validate(f)
            for f in state.get("fits", [])
        ]
        reader_md, updated_trace, ranked = await rescore_with_clinician_update(
            patient,
            trials,
            prior_fits,
            prior_trace,
            note,
            gateway,
            playbook=playbook,
            memory_store=memory_store,
        )
        return {
            "status": "rescored",
            "reader_md": reader_md,
            "audit_trace": updated_trace.model_dump(mode="json"),
            "fits": [f.model_dump(mode="json") for f in ranked],
        }

    builder = StateGraph(ReviewState)
    builder.add_node("clinician_review", review_node)
    builder.add_node("rescore", rescore_node)
    builder.add_edge(START, "clinician_review")
    builder.add_edge("rescore", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


async def rescore_with_clinician_update(
    patient: PatientProfile,
    trials: list[TrialRecord],
    prior_fits: list[TrialFit],
    prior_trace: AuditTrace,
    clinician_note: str,
    gateway: LLMGateway,
    *,
    playbook: PolicyPlaybook | None = None,
    memory_store: PatientMemoryStore | None = None,
) -> tuple[str, AuditTrace, list[TrialFit]]:
    """Patch patient context with clinician HITL reply, re-evaluate uncertain trials, and re-rank."""
    note = clinician_note.strip()
    if not note:
        reader_md, final_trace = build_dual_report(patient, prior_fits, prior_trace)
        return reader_md, final_trace, prior_fits

    updated_note = f"{patient.clinical_note.strip()}\nClinician update: {note}".strip()
    updated_patient = patient.model_copy(update={"clinical_note": updated_note})
    if memory_store is not None:
        memory_store.add_note(
            f"hitl-{prior_trace.run_id}",
            note,
            keywords=[w.lower() for w in note.split() if len(w) > 2][:6],
            tags=["hitl", "clinician_update"],
            context="HITL review supplement",
        )

    uncertain_ids = {f.nct_id for f in prior_fits if f.missing_information}
    by_id = {t.nct_id: t for t in trials}
    policy_text = (
        playbook.render_for_prompt(exclude_case_id=patient.patient_id) if playbook else ""
    )
    targets = [by_id[tid] for tid in uncertain_ids if tid in by_id]
    branches = await asyncio.gather(
        *[_evaluate_single_branch(updated_patient, t, gateway, policy_text) for t in targets]
    )

    refreshed = {fit.nct_id: fit for fit, _, _, _, _, _ in branches}
    merged = [refreshed.get(f.nct_id, f) for f in prior_fits]
    ranked = rank_trial_fits(merged)

    new_tokens = dict(prior_trace.slot_tokens)
    extra_downgraded = 0
    extra_events: list[ExecutionEvent] = []
    for _, downgraded, _, _, b_tokens, b_events in branches:
        extra_downgraded += downgraded
        extra_events.extend(b_events)
        for slot, count in b_tokens.items():
            new_tokens[slot] = new_tokens.get(slot, 0) + count

    updated_trace = prior_trace.model_copy(
        update={
            "slot_tokens": new_tokens,
            "events": [*prior_trace.events, *extra_events],
            "claims_admitted": sum(len(f.claims) for f in ranked),
            "claims_downgraded_unverified": prior_trace.claims_downgraded_unverified
            + extra_downgraded,
            "warnings": [*prior_trace.warnings, f"hitl_rescored:{len(targets)}_trials"],
        }
    )
    reader_md, final_trace = build_dual_report(updated_patient, ranked, updated_trace)
    return reader_md, final_trace, ranked
